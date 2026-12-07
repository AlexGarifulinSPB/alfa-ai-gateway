from __future__ import annotations

import asyncio
import json
import logging
import os
import re
import time
import uuid
from contextlib import asynccontextmanager
from typing import Any

import httpx
import uvicorn
from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse, StreamingResponse

from . import __version__
from .anthropic import anthropic_request, anthropic_response, anthropic_stream
from .discovery import DiscoveryService
from .errors import GatewayError
from .gateway import CircuitBreaker, Gateway, OpenAICompatibleAdapter
from .pdn import contains_personal_data
from .registry import Registry
from .registry_store import RegistryStore
from .responses import responses_request, responses_response, responses_stream
from .routing import Router
from .security import AuthManager, ClientIdentity

logger = logging.getLogger("alfa_ai_gateway")
logging.basicConfig(level=os.environ.get("LOG_LEVEL", "INFO"), format="%(message)s")
_REQUEST_ID = re.compile(r"^[A-Za-z0-9._-]{1,100}$")
_CLASSIFICATIONS = {"public", "internal", "personal", "private", "pdn"}


def _error_content(exc: GatewayError) -> dict[str, Any]:
    return {"error": {"message": exc.message, "type": "gateway_error", "code": exc.code}}


def _openai_stream(data: dict[str, Any]):
    choices = data.get("choices") if isinstance(data.get("choices"), list) else []
    stream_choices = []
    for choice in choices:
        if not isinstance(choice, dict):
            continue
        message = choice.get("message") if isinstance(choice.get("message"), dict) else {}
        delta = {"role": message.get("role", "assistant"), "content": message.get("content", "")}
        if isinstance(message.get("tool_calls"), list):
            delta["tool_calls"] = message["tool_calls"]
        stream_choices.append({
            "index": choice.get("index", 0),
            "delta": delta,
            "finish_reason": choice.get("finish_reason", "stop"),
        })
    chunk = {
        "id": data.get("id", "chatcmpl-gateway"),
        "object": "chat.completion.chunk",
        "created": data.get("created", int(time.time())),
        "model": data.get("model"),
        "choices": stream_choices,
    }
    if isinstance(data.get("usage"), dict):
        chunk["usage"] = data["usage"]
    yield f"data: {json.dumps(chunk, ensure_ascii=False)}\n\n"
    yield "data: [DONE]\n\n"


def _prompt(payload: dict[str, Any]) -> str:
    parts: list[str] = []
    messages = payload.get("messages", [])
    if isinstance(messages, list):
        for message in messages:
            if isinstance(message, dict):
                content = message.get("content")
                if isinstance(content, str):
                    parts.append(content)
                elif isinstance(content, list):
                    parts.extend(
                        part.get("text", "")
                        for part in content
                        if isinstance(part, dict) and isinstance(part.get("text"), str)
                    )
    source = payload.get("input")
    if isinstance(source, str):
        parts.append(source)
    elif isinstance(source, list):
        parts.extend(item for item in source if isinstance(item, str))
    return "\n".join(parts)


def create_app(
    registry: Registry | None = None,
    auth: AuthManager | None = None,
    http_client: httpx.AsyncClient | None = None,
    registry_store: RegistryStore | None = None,
    discovery: DiscoveryService | None = None,
    discovery_enabled: bool | None = None,
) -> FastAPI:
    if registry_store is None:
        approved_path = os.environ.get("AI_GATEWAY_APPROVED_REGISTRY_PATH", "config/models.approved.yaml")
        if registry is None:
            registry_store = RegistryStore.from_paths(
                os.environ.get("AI_GATEWAY_REGISTRY_PATH", "config/models.yaml"),
                approved_path,
            )
        else:
            registry_store = RegistryStore.from_registry(registry, approved_path)
    auth = auth or AuthManager.from_env()
    owns_client = http_client is None
    client = http_client or httpx.AsyncClient()
    gateway = Gateway(Router(registry_store.registry), OpenAICompatibleAdapter(client), CircuitBreaker())
    discovery = discovery or DiscoveryService.from_files(
        os.environ.get("AI_GATEWAY_DISCOVERY_SOURCES", "config/discovery.sources.yaml"),
        os.environ.get("AI_GATEWAY_DISCOVERY_CANDIDATES", "config/discovery/candidates.json"),
        registry_store,
        client,
    )
    if discovery_enabled is None:
        discovery_enabled = os.environ.get("AI_GATEWAY_DISCOVERY_ENABLED", "true").lower() == "true"

    @asynccontextmanager
    async def lifespan(_: FastAPI):
        scan_task = None
        if discovery_enabled:
            async def scan_loop() -> None:
                await asyncio.sleep(float(os.environ.get("AI_GATEWAY_DISCOVERY_INITIAL_DELAY", "5")))
                while True:
                    try:
                        await discovery.scan()
                    except Exception as exc:
                        logger.warning("scheduled discovery failed: %s", type(exc).__name__)
                    await asyncio.sleep(float(os.environ.get("AI_GATEWAY_DISCOVERY_INTERVAL_SECONDS", "21600")))

            scan_task = asyncio.create_task(scan_loop())
        try:
            yield
        finally:
            if scan_task:
                scan_task.cancel()
                await asyncio.gather(scan_task, return_exceptions=True)
            if owns_client:
                await client.aclose()

    app = FastAPI(title="Alfa AI Gateway", version=__version__, lifespan=lifespan)
    app.state.gateway = gateway
    app.state.discovery = discovery

    @app.middleware("http")
    async def request_context(request: Request, call_next):
        supplied_id = request.headers.get("X-Request-ID", "")
        request_id = supplied_id if _REQUEST_ID.fullmatch(supplied_id) else uuid.uuid4().hex
        request.state.request_id = request_id
        request.state.client = "unauthenticated"
        started = time.monotonic()
        response = await call_next(request)
        response.headers["X-Request-ID"] = request_id
        elapsed_ms = round((time.monotonic() - started) * 1000, 2)
        logger.info(json.dumps({
            "event": "http_request",
            "request_id": request_id,
            "client": request.state.client,
            "method": request.method,
            "path": request.url.path,
            "status": response.status_code,
            "selected_model": response.headers.get("X-AI-Gateway-Model"),
            "latency_ms": elapsed_ms,
        }, ensure_ascii=False))
        return response

    @app.exception_handler(GatewayError)
    async def gateway_error_handler(request: Request, exc: GatewayError):
        return JSONResponse(
            status_code=exc.status_code,
            content=_error_content(exc),
            headers={"X-Request-ID": getattr(request.state, "request_id", uuid.uuid4().hex)},
        )

    async def identity(request: Request) -> ClientIdentity:
        authorization = request.headers.get("Authorization")
        if not authorization and request.url.path == "/v1/messages":
            api_key = request.headers.get("X-API-Key")
            authorization = f"Bearer {api_key}" if api_key else None
        result = auth.authenticate(authorization)
        request.state.client = result.name
        return result

    async def admin_identity(request: Request) -> ClientIdentity:
        result = await identity(request)
        if result.role != "admin":
            raise GatewayError(403, "admin_required", "An administrative API key is required")
        return result

    async def json_object(request: Request) -> dict[str, Any]:
        try:
            payload = await request.json()
        except (json.JSONDecodeError, UnicodeDecodeError) as exc:
            raise GatewayError(400, "invalid_json", "The request body must be valid JSON") from exc
        if not isinstance(payload, dict):
            raise GatewayError(400, "invalid_request", "The request body must be a JSON object")
        return payload

    def classification(request: Request, payload: dict[str, Any]) -> str:
        body_value = payload.pop("data_classification", None)
        header_value = request.headers.get("X-Data-Classification")
        values = [value for value in (body_value, header_value) if value is not None]
        if any(not isinstance(value, str) or value.lower() not in _CLASSIFICATIONS for value in values):
            raise GatewayError(400, "invalid_data_classification", "Unknown data classification")
        if any(value.lower() in {"personal", "private", "pdn"} for value in values):
            return "personal"
        return values[0].lower() if values else "internal"

    async def execute(request: Request, operation: str) -> JSONResponse | StreamingResponse:
        await identity(request)
        payload = await json_object(request)
        requested_model = payload.get("model")
        if not isinstance(requested_model, str) or not requested_model:
            raise GatewayError(422, "model_required", "The model field is required")
        if operation in {"chat", "anthropic"}:
            messages = payload.get("messages")
            if not isinstance(messages, list) or not messages:
                raise GatewayError(422, "messages_required", "A non-empty messages array is required")
        elif "input" not in payload:
            raise GatewayError(422, "input_required", "The input field is required")
        data_class = classification(request, payload)
        personal_data = contains_personal_data(payload, data_class)
        stream = operation in {"chat", "responses", "anthropic"} and payload.get("stream") is True
        if operation == "responses":
            upstream_payload = responses_request(payload)
        elif operation == "anthropic":
            upstream_payload = anthropic_request(payload)
        else:
            upstream_payload = dict(payload)
        upstream_payload.pop("stream", None)
        result = await gateway.execute(
            "chat" if operation in {"responses", "anthropic"} else operation,
            requested_model,
            upstream_payload,
            personal_data=personal_data,
            prompt=_prompt(upstream_payload),
        )
        headers = {
            "X-AI-Gateway-Model": result.model_id,
            "X-AI-Gateway-Attempts": str(result.attempts),
        }
        if result.routing_score is not None:
            headers["X-AI-Gateway-Score"] = f"{result.routing_score:.2f}"
        if result.routing_tier is not None:
            headers["X-AI-Gateway-Tier"] = result.routing_tier
        if operation == "responses":
            if stream:
                return StreamingResponse(
                    responses_stream(result.data),
                    media_type="text/event-stream",
                    headers={**headers, "Cache-Control": "no-cache"},
                )
            return JSONResponse(content=responses_response(result.data), headers=headers)
        if operation == "anthropic":
            if stream:
                return StreamingResponse(
                    anthropic_stream(result.data),
                    media_type="text/event-stream",
                    headers={**headers, "Cache-Control": "no-cache"},
                )
            return JSONResponse(content=anthropic_response(result.data), headers=headers)
        if stream:
            return StreamingResponse(
                _openai_stream(result.data),
                media_type="text/event-stream",
                headers={**headers, "Cache-Control": "no-cache"},
            )
        return JSONResponse(content=result.data, headers=headers)

    @app.post("/v1/routing/evaluate")
    async def routing_evaluate(request: Request) -> dict[str, Any]:
        await identity(request)
        payload = await json_object(request)
        prompt = payload.get("prompt")
        if not isinstance(prompt, str) or not prompt.strip():
            raise GatewayError(422, "prompt_required", "A non-empty prompt is required")
        requested_model = payload.get("model", "auto")
        if not isinstance(requested_model, str) or not requested_model:
            raise GatewayError(422, "model_required", "The model field must be a non-empty string")
        operation = payload.get("operation", "chat")
        if operation not in {"chat", "embeddings"}:
            raise GatewayError(400, "invalid_operation", "The operation must be chat or embeddings")
        output_tokens = payload.get("max_output_tokens", 1024)
        if isinstance(output_tokens, bool) or not isinstance(output_tokens, int) or not 1 <= output_tokens <= 1_000_000:
            raise GatewayError(400, "invalid_max_output_tokens", "max_output_tokens must be between 1 and 1000000")
        file_write = payload.get("file_write", False)
        if not isinstance(file_write, bool):
            raise GatewayError(400, "invalid_file_write", "file_write must be a boolean")
        include_disabled = payload.get("include_disabled", False)
        if not isinstance(include_disabled, bool):
            raise GatewayError(400, "invalid_include_disabled", "include_disabled must be a boolean")
        data_class = classification(request, payload)
        personal_data = contains_personal_data({"input": prompt}, data_class)
        return gateway.router.evaluate(
            requested_model,
            operation,
            personal_data=personal_data,
            prompt=prompt,
            max_output_tokens=output_tokens,
            file_write=file_write,
            include_disabled=include_disabled,
        ).report

    @app.get("/health")
    async def health() -> dict[str, Any]:
        return {
            "status": "ok",
            "version": __version__,
            "configured_models": len(registry_store.registry.models),
            "enabled_models": len(registry_store.registry.enabled_models),
            "discovery_enabled": discovery_enabled,
            "pending_candidates": len(discovery.candidates.list("pending")),
        }

    @app.get("/v1/models")
    async def models(request: Request) -> dict[str, Any]:
        await identity(request)
        created = int(time.time())
        current = registry_store.registry
        data = [
            {
                "id": model.id,
                "object": "model",
                "created": created,
                "owned_by": "alfa-ai-gateway",
                "x_capabilities": sorted(model.capabilities),
            }
            for model in current.enabled_models
        ]
        virtual = {
            alias
            for alias, model_ids in current.aliases.items()
            if any(current.get_enabled(model_id) for model_id in model_ids)
        }
        if any("chat" in model.capabilities for model in current.enabled_models):
            virtual.add("auto")
        if any(model.personal_data_allowed for model in current.enabled_models):
            virtual.add("private")
        for alias in sorted(virtual):
            data.append({
                "id": alias,
                "object": "model",
                "created": created,
                "owned_by": "alfa-ai-gateway",
                "x_virtual": True,
            })
        return {"object": "list", "data": data}

    @app.get("/v1/discovery/sources")
    async def discovery_sources(request: Request) -> dict[str, Any]:
        await admin_identity(request)
        return {"data": [source.model_dump() for source in discovery.sources]}

    @app.get("/v1/discovery/candidates")
    async def discovery_candidates(request: Request, status: str = "pending") -> dict[str, Any]:
        await admin_identity(request)
        if status not in {"pending", "approved", "rejected", "all"}:
            raise GatewayError(400, "invalid_candidate_status", "Unknown candidate status")
        candidates = discovery.candidates.list(None if status == "all" else status)
        return {"data": [candidate.model_dump(mode="json") for candidate in candidates]}

    @app.post("/v1/discovery/scan")
    async def discovery_scan(request: Request) -> dict[str, Any]:
        await admin_identity(request)
        return await discovery.scan()

    @app.post("/v1/discovery/candidates/{candidate_id}/validation")
    async def discovery_validate(request: Request, candidate_id: str) -> dict[str, Any]:
        actor = await admin_identity(request)
        payload = await json_object(request)
        candidate = discovery.record_validation(candidate_id, actor.name, payload)
        return {"ok": True, "candidate": candidate.model_dump(mode="json")}

    @app.post("/v1/discovery/candidates/{candidate_id}/approve")
    async def discovery_approve(request: Request, candidate_id: str) -> dict[str, Any]:
        actor = await admin_identity(request)
        model = discovery.approve(candidate_id, actor.name)
        gateway.router.registry = registry_store.registry
        return {"ok": True, "model": model.model_dump(mode="json")}

    @app.post("/v1/discovery/candidates/{candidate_id}/reject")
    async def discovery_reject(request: Request, candidate_id: str) -> dict[str, Any]:
        actor = await admin_identity(request)
        candidate = discovery.reject(candidate_id, actor.name)
        return {"ok": True, "candidate": candidate.model_dump(mode="json")}

    @app.post("/v1/messages", response_model=None)
    async def anthropic_messages(request: Request) -> JSONResponse | StreamingResponse:
        return await execute(request, "anthropic")

    @app.post("/v1/chat/completions")
    async def chat_completions(request: Request) -> JSONResponse:
        return await execute(request, "chat")

    @app.post("/v1/responses", response_model=None)
    async def responses(request: Request) -> JSONResponse | StreamingResponse:
        return await execute(request, "responses")

    @app.post("/v1/embeddings")
    async def embeddings(request: Request) -> JSONResponse:
        return await execute(request, "embeddings")

    return app


app = create_app()


def run() -> None:
    uvicorn.run(
        "app.main:app",
        host=os.environ.get("AI_GATEWAY_HOST", "127.0.0.1"),
        port=int(os.environ.get("AI_GATEWAY_PORT", "8080")),
        reload=False,
    )


if __name__ == "__main__":
    run()
