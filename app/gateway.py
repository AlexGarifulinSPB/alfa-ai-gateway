from __future__ import annotations

import asyncio
import os
import time
from dataclasses import dataclass
from typing import Any

import httpx

from .claude_cli import ClaudeCli, ClaudeCliError
from .codex_cli import CodexCli, CodexCliError
from .errors import GatewayError, UpstreamError
from .registry import ModelDefinition
from .routing import Router


# Codex advertises exec_command/write_stdin instead of a separate Write tool;
# a shell command can create or modify files, so these requests need the same policy.
_FILE_WRITE_TOOLS = {"Write", "Edit", "MultiEdit", "NotebookEdit", "exec_command", "write_stdin"}


def uses_file_write(payload: dict[str, Any]) -> bool:
    tools = payload.get("tools")
    if not isinstance(tools, list):
        return False
    for tool in tools:
        if not isinstance(tool, dict):
            continue
        name = tool.get("name")
        function = tool.get("function")
        if name is None and isinstance(function, dict):
            name = function.get("name")
        if name in _FILE_WRITE_TOOLS:
            return True
    return False


@dataclass(frozen=True)
class GatewayResult:
    data: dict[str, Any]
    model_id: str
    attempts: int
    routing_score: float | None = None
    routing_tier: str | None = None


class CircuitBreaker:
    def __init__(self, failure_threshold: int = 2, open_seconds: float = 30) -> None:
        self.failure_threshold = failure_threshold
        self.open_seconds = open_seconds
        self._failures: dict[str, int] = {}
        self._open_until: dict[str, float] = {}

    def allows(self, model_id: str) -> bool:
        return self._open_until.get(model_id, 0) <= time.monotonic()

    def success(self, model_id: str) -> None:
        self._failures.pop(model_id, None)
        self._open_until.pop(model_id, None)

    def failure(self, model_id: str) -> None:
        failures = self._failures.get(model_id, 0) + 1
        self._failures[model_id] = failures
        if failures >= self.failure_threshold:
            self._open_until[model_id] = time.monotonic() + self.open_seconds
            self._failures[model_id] = 0


class OpenAICompatibleAdapter:
    def __init__(self, client: httpx.AsyncClient) -> None:
        self.client = client

    async def request(
        self,
        model: ModelDefinition,
        operation: str,
        payload: dict[str, Any],
    ) -> dict[str, Any]:
        if model.provider == "claude_cli":
            return await self._claude_cli_request(model, operation, payload)
        if model.provider == "codex_cli":
            return await self._codex_cli_request(model, operation, payload)
        if model.provider == "anthropic":
            return await self._anthropic_request(model, operation, payload)
        headers = {"Content-Type": "application/json"}
        if model.api_key_env:
            api_key = os.environ.get(model.api_key_env)
            if api_key:
                headers["Authorization"] = f"Bearer {api_key}"
        body = dict(payload)
        body["model"] = model.upstream_model
        path = "/chat/completions" if operation == "chat" else "/embeddings"
        try:
            response = await self.client.post(
                f"{model.base_url}{path}",
                json=body,
                headers=headers,
                timeout=model.timeout_seconds,
            )
        except httpx.TimeoutException as exc:
            raise UpstreamError(
                503, "upstream_timeout", "The model did not respond in time",
                retryable=True, model_id=model.id,
            ) from exc
        except httpx.HTTPError as exc:
            raise UpstreamError(
                503, "upstream_unavailable", "The model endpoint is unavailable",
                retryable=True, model_id=model.id,
            ) from exc
        if response.status_code >= 400:
            raise self._http_error(model, response.status_code)
        try:
            data = response.json()
        except ValueError as exc:
            raise UpstreamError(
                502, "invalid_upstream_response", "The model returned a non-JSON response",
                retryable=False, model_id=model.id,
            ) from exc
        if not isinstance(data, dict):
            raise UpstreamError(
                502, "invalid_upstream_response", "The model returned an invalid response",
                retryable=False, model_id=model.id,
            )
        return data

    async def _claude_cli_request(
        self,
        model: ModelDefinition,
        operation: str,
        payload: dict[str, Any],
    ) -> dict[str, Any]:
        if operation != "chat":
            raise GatewayError(400, "unsupported_claude_cli_operation", "Claude CLI models support chat only")
        parts = []
        for message in payload.get("messages", []):
            if not isinstance(message, dict):
                raise GatewayError(400, "invalid_claude_cli_message", "Each message must be an object")
            role = message.get("role")
            if role not in {"system", "user", "assistant"}:
                raise GatewayError(400, "unsupported_claude_cli_role", "Only system, user and assistant roles are supported")
            text = self._anthropic_text(message.get("content"))
            parts.append(text if len(payload["messages"]) == 1 and role == "user" else f"{role.title()}:\n{text}")
        prompt = "\n\n".join(parts)
        if len(parts) > 1:
            prompt += "\n\nAssistant:"
        try:
            data = await ClaudeCli(model.cli_command or "claude").run(
                input_text=prompt,
                model=model.upstream_model,
                timeout=model.timeout_seconds,
            )
        except ClaudeCliError as exc:
            raise UpstreamError(
                503, "claude_cli_unavailable", "Claude CLI could not serve the request",
                retryable=True, model_id=model.id,
            ) from exc
        usage = data.get("usage") if isinstance(data.get("usage"), dict) else {}
        prompt_tokens = usage.get("input_tokens", 0)
        completion_tokens = usage.get("output_tokens", 0)
        model_usage = data.get("modelUsage") if isinstance(data.get("modelUsage"), dict) else {}
        return {
            "id": data.get("session_id", "chatcmpl-claude-cli"),
            "object": "chat.completion",
            "created": int(time.time()),
            "model": next(iter(model_usage), model.upstream_model),
            "choices": [{
                "index": 0,
                "message": {"role": "assistant", "content": data["result"]},
                "finish_reason": "stop",
            }],
            "usage": {
                "prompt_tokens": prompt_tokens,
                "completion_tokens": completion_tokens,
                "total_tokens": prompt_tokens + completion_tokens,
            },
        }

    async def _codex_cli_request(
        self,
        model: ModelDefinition,
        operation: str,
        payload: dict[str, Any],
    ) -> dict[str, Any]:
        if operation != "chat":
            raise GatewayError(400, "unsupported_codex_cli_operation", "Codex CLI models support chat only")
        parts = []
        for message in payload.get("messages", []):
            if not isinstance(message, dict):
                raise GatewayError(400, "invalid_codex_cli_message", "Each message must be an object")
            role = message.get("role")
            if role not in {"system", "user", "assistant"}:
                raise GatewayError(400, "unsupported_codex_cli_role", "Only system, user and assistant roles are supported")
            text = self._anthropic_text(message.get("content"))
            parts.append(text if len(payload["messages"]) == 1 and role == "user" else f"{role.title()}:\n{text}")
        prompt = "\n\n".join(parts)
        if len(parts) > 1:
            prompt += "\n\nAssistant:"
        try:
            data = await CodexCli(model.cli_command or "codex").run(
                input_text=prompt,
                model=model.upstream_model,
                timeout=model.timeout_seconds,
            )
        except CodexCliError as exc:
            raise UpstreamError(
                503, "codex_cli_unavailable", "Codex CLI could not serve the request",
                retryable=True, model_id=model.id,
            ) from exc
        usage = data.get("usage") if isinstance(data.get("usage"), dict) else {}
        prompt_tokens = usage.get("input_tokens", 0)
        completion_tokens = usage.get("output_tokens", 0)
        return {
            "id": data.get("thread_id", "chatcmpl-codex-cli"),
            "object": "chat.completion",
            "created": int(time.time()),
            "model": model.upstream_model,
            "choices": [{
                "index": 0,
                "message": {"role": "assistant", "content": data["result"]},
                "finish_reason": "stop",
            }],
            "usage": {
                "prompt_tokens": prompt_tokens,
                "completion_tokens": completion_tokens,
                "total_tokens": prompt_tokens + completion_tokens,
            },
        }

    async def _anthropic_request(
        self,
        model: ModelDefinition,
        operation: str,
        payload: dict[str, Any],
    ) -> dict[str, Any]:
        if operation != "chat":
            raise GatewayError(400, "unsupported_anthropic_operation", "Anthropic models support chat only")
        headers = {
            "Content-Type": "application/json",
            "anthropic-version": os.environ.get("ANTHROPIC_VERSION", "2023-06-01"),
        }
        if model.api_key_env:
            api_key = os.environ.get(model.api_key_env)
            if api_key:
                headers["x-api-key"] = api_key
        try:
            response = await self.client.post(
                f"{model.base_url}/messages",
                json=self._anthropic_body(model, payload),
                headers=headers,
                timeout=model.timeout_seconds,
            )
        except httpx.TimeoutException as exc:
            raise UpstreamError(
                503, "upstream_timeout", "The model did not respond in time",
                retryable=True, model_id=model.id,
            ) from exc
        except httpx.HTTPError as exc:
            raise UpstreamError(
                503, "upstream_unavailable", "The model endpoint is unavailable",
                retryable=True, model_id=model.id,
            ) from exc
        if response.status_code >= 400:
            raise self._http_error(model, response.status_code)
        try:
            data = response.json()
        except ValueError as exc:
            raise UpstreamError(
                502, "invalid_upstream_response", "The model returned a non-JSON response",
                retryable=False, model_id=model.id,
            ) from exc
        if not isinstance(data, dict) or not isinstance(data.get("content"), list):
            raise UpstreamError(
                502, "invalid_upstream_response", "The model returned an invalid response",
                retryable=False, model_id=model.id,
            )
        return self._anthropic_response(data)

    @staticmethod
    def _anthropic_text(content: Any) -> str:
        if isinstance(content, str):
            return content
        if isinstance(content, list):
            parts = []
            for part in content:
                if not isinstance(part, dict) or part.get("type") != "text" or not isinstance(part.get("text"), str):
                    raise GatewayError(
                        400, "unsupported_anthropic_content", "Only text content is supported for Anthropic models",
                    )
                parts.append(part["text"])
            return "".join(parts)
        raise GatewayError(400, "unsupported_anthropic_content", "Message content must be text")

    @classmethod
    def _anthropic_body(cls, model: ModelDefinition, payload: dict[str, Any]) -> dict[str, Any]:
        system_parts: list[str] = []
        messages: list[dict[str, str]] = []
        for message in payload.get("messages", []):
            if not isinstance(message, dict):
                raise GatewayError(400, "invalid_anthropic_message", "Each message must be an object")
            role = message.get("role")
            text = cls._anthropic_text(message.get("content"))
            if role == "system":
                system_parts.append(text)
            elif role in {"user", "assistant"}:
                if messages and messages[-1]["role"] == role:
                    messages[-1]["content"] += "\n" + text
                else:
                    messages.append({"role": role, "content": text})
            else:
                raise GatewayError(400, "unsupported_anthropic_role", "Only system, user and assistant roles are supported")
        if not messages:
            raise GatewayError(400, "messages_required", "At least one user or assistant message is required")
        max_tokens = payload.get("max_tokens", payload.get("max_completion_tokens", 1024))
        if isinstance(max_tokens, bool) or not isinstance(max_tokens, int) or max_tokens < 1:
            raise GatewayError(400, "invalid_max_tokens", "max_tokens must be a positive integer")
        body: dict[str, Any] = {
            "model": model.upstream_model,
            "messages": messages,
            "max_tokens": max_tokens,
        }
        if system_parts:
            body["system"] = "\n\n".join(system_parts)
        for option in ("temperature", "top_p", "top_k"):
            if option in payload:
                body[option] = payload[option]
        if "stop" in payload:
            stop = payload["stop"]
            if isinstance(stop, str):
                stop = [stop]
            if not isinstance(stop, list) or not all(isinstance(item, str) for item in stop):
                raise GatewayError(400, "invalid_stop", "stop must be a string or an array of strings")
            body["stop_sequences"] = stop
        return body

    @staticmethod
    def _anthropic_response(data: dict[str, Any]) -> dict[str, Any]:
        text = "".join(
            block.get("text", "")
            for block in data["content"]
            if isinstance(block, dict) and block.get("type") == "text" and isinstance(block.get("text"), str)
        )
        usage = data.get("usage") if isinstance(data.get("usage"), dict) else {}
        prompt_tokens = usage.get("input_tokens", 0)
        completion_tokens = usage.get("output_tokens", 0)
        finish_reason = {
            "end_turn": "stop",
            "stop_sequence": "stop",
            "max_tokens": "length",
            "refusal": "content_filter",
        }.get(data.get("stop_reason"), "stop")
        return {
            "id": data.get("id", "chatcmpl-anthropic"),
            "object": "chat.completion",
            "created": int(time.time()),
            "model": data.get("model"),
            "choices": [{
                "index": 0,
                "message": {"role": "assistant", "content": text},
                "finish_reason": finish_reason,
            }],
            "usage": {
                "prompt_tokens": prompt_tokens,
                "completion_tokens": completion_tokens,
                "total_tokens": prompt_tokens + completion_tokens,
            },
        }

    @staticmethod
    def _http_error(model: ModelDefinition, status: int) -> UpstreamError:
        retryable = status == 429 or status >= 500
        code = "upstream_rate_limited" if status == 429 else "upstream_unavailable"
        http_status = 503 if retryable else 502
        if status in {400, 404, 422}:
            code = "upstream_rejected_request"
            http_status = 400 if status in {400, 422} else 502
        elif status in {401, 403}:
            code = "upstream_authentication_failed"
        return UpstreamError(
            http_status,
            code,
            "The model provider rejected or could not serve the request",
            retryable=retryable,
            model_id=model.id,
        )


class Gateway:
    def __init__(
        self,
        router: Router,
        adapter: OpenAICompatibleAdapter,
        breaker: CircuitBreaker | None = None,
    ) -> None:
        self.router = router
        self.adapter = adapter
        self.breaker = breaker or CircuitBreaker()
        self.local_gpu_lock = asyncio.Lock()

    async def execute(
        self,
        operation: str,
        requested_model: str,
        payload: dict[str, Any],
        *,
        personal_data: bool,
        prompt: str,
    ) -> GatewayResult:
        configured_output = payload.get("max_tokens", payload.get("max_completion_tokens", 1024))
        output_limit = (
            configured_output
            if isinstance(configured_output, int) and not isinstance(configured_output, bool) and configured_output > 0
            else 1024
        )
        evaluation = self.router.evaluate(
            requested_model,
            operation,
            personal_data=personal_data,
            prompt=prompt,
            max_output_tokens=output_limit,
            file_write=uses_file_write(payload),
        )
        attempts = 0
        last_error: UpstreamError | None = None
        for model in evaluation.candidates:
            if not self.breaker.allows(model.id):
                continue
            for _ in range(model.max_retries + 1):
                attempts += 1
                try:
                    if model.matrix_slot == "local":
                        async with self.local_gpu_lock:
                            data = await self.adapter.request(model, operation, payload)
                    else:
                        data = await self.adapter.request(model, operation, payload)
                    self.breaker.success(model.id)
                    data.setdefault("model", model.upstream_model)
                    return GatewayResult(
                        data=data,
                        model_id=model.id,
                        attempts=attempts,
                        routing_score=evaluation.scores.get(model.id),
                        routing_tier=evaluation.report["task"]["tier"],
                    )
                except UpstreamError as exc:
                    last_error = exc
                    if not exc.retryable:
                        raise
            self.breaker.failure(model.id)
        if last_error is not None:
            raise last_error
        raise GatewayError(503, "no_healthy_model", "No eligible model is currently healthy")
