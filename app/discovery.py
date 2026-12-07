from __future__ import annotations

import asyncio
import datetime as dt
import hashlib
import json
import logging
import os
from pathlib import Path
from typing import Any, Literal
import uuid

import httpx
import yaml
from pydantic import BaseModel, Field

from .claude_cli import ClaudeCli, ClaudeCliError
from .codex_cli import CodexCli, CodexCliError
from .errors import GatewayError
from .registry import ModelDefinition
from .registry_store import RegistryStore
from .validation import CandidateValidation

logger = logging.getLogger("alfa_ai_gateway.discovery")


def utc_now() -> str:
    return dt.datetime.now(dt.timezone.utc).isoformat()


class DiscoverySource(BaseModel):
    id: str
    provider: str
    protocol: Literal["openai", "anthropic", "claude_cli", "codex_cli"] = "openai"
    base_url: str
    api_key_env: str | None = None
    cli_command: str | None = None
    enabled: bool = True
    matrix_slot: Literal["local", "claude_api", "codex", "kimi", "antigravity"] | None = None


class Candidate(BaseModel):
    id: str
    registry_id: str
    provider: str
    protocol: Literal["openai", "anthropic", "claude_cli", "codex_cli"] = "openai"
    source_id: str
    model: str
    base_url: str
    api_key_env: str | None = None
    cli_command: str | None = None
    matrix_slot: Literal["local", "claude_api", "codex", "kimi", "antigravity"] | None = None
    capabilities: set[Literal["chat", "embeddings"]]
    discovery_status: str
    status: Literal["pending", "approved", "rejected"] = "pending"
    first_seen_at: str
    validation: CandidateValidation | None = None
    validated_at: str | None = None
    validated_by: str | None = None
    decided_at: str | None = None
    decided_by: str | None = None


class CandidateStore:
    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)

    def list(self, status: str | None = None) -> list[Candidate]:
        candidates = self._read()
        return [candidate for candidate in candidates if status is None or candidate.status == status]

    def get(self, candidate_id: str) -> Candidate:
        candidate = next((item for item in self._read() if item.id == candidate_id), None)
        if candidate is None:
            raise GatewayError(404, "candidate_not_found", "The discovery candidate does not exist")
        return candidate

    def add(self, candidate: Candidate) -> None:
        candidates = self._read()
        if any(item.id == candidate.id for item in candidates):
            return
        candidates.append(candidate)
        self._write(candidates)

    def record_validation(
        self,
        candidate_id: str,
        validation: CandidateValidation,
        actor: str,
    ) -> Candidate:
        candidates = self._read()
        candidate = next((item for item in candidates if item.id == candidate_id), None)
        if candidate is None:
            raise GatewayError(404, "candidate_not_found", "The discovery candidate does not exist")
        if candidate.status != "pending":
            raise GatewayError(409, "candidate_already_decided", "The discovery candidate has already been decided")
        updated = candidate.model_copy(update={
            "validation": validation,
            "validated_at": utc_now(),
            "validated_by": actor,
        })
        candidates[candidates.index(candidate)] = updated
        self._write(candidates)
        return updated

    def decide(self, candidate_id: str, status: str, actor: str) -> Candidate:
        candidates = self._read()
        candidate = next((item for item in candidates if item.id == candidate_id), None)
        if candidate is None:
            raise GatewayError(404, "candidate_not_found", "The discovery candidate does not exist")
        if candidate.status != "pending":
            raise GatewayError(409, "candidate_already_decided", "The discovery candidate has already been decided")
        updated = candidate.model_copy(update={"status": status, "decided_at": utc_now(), "decided_by": actor})
        candidates[candidates.index(candidate)] = updated
        self._write(candidates)
        return updated

    def _read(self) -> list[Candidate]:
        try:
            raw = json.loads(self.path.read_text(encoding="utf-8"))
        except FileNotFoundError:
            return []
        except (OSError, ValueError) as exc:
            raise GatewayError(503, "candidate_store_error", "The discovery candidate store cannot be read") from exc
        return [Candidate.model_validate(item) for item in raw.get("candidates", [])]

    def _write(self, candidates: list[Candidate]) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        temporary = self.path.with_name(f".{self.path.name}.{uuid.uuid4().hex}.tmp")
        payload = {"candidates": [candidate.model_dump(mode="json") for candidate in candidates]}
        try:
            temporary.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
            os.replace(temporary, self.path)
        finally:
            temporary.unlink(missing_ok=True)


class OwnerNotifier:
    def __init__(self, client: httpx.AsyncClient) -> None:
        self.client = client

    async def notify(self, candidates: list[Candidate]) -> bool:
        key = os.environ.get("ALFA_ROUTER_API_KEY")
        if not key:
            return False
        url = os.environ.get("ALFA_ROUTER_URL", "http://127.0.0.1:8090")
        lines = [f"• {item.model} ({item.provider}), кандидат {item.id}" for item in candidates[:10]]
        text = "Обнаружены новые модели. Сначала validation, затем approve в AI Gateway.\n" + "\n".join(lines)
        if len(candidates) > 10:
            text += f"\nИ ещё {len(candidates) - 10}. Требуется validation и approve администратора."
        else:
            text += "\nАвтоматически модели не включены: нужен пройденный validation и approve администратора."
        try:
            response = await self.client.post(
                f"{url.rstrip('/')}/api/ai/notify_owner",
                json={
                    "provider": "alfa-ai-gateway",
                    "session_id": "",
                    "project": "Рабочий портфель",
                    "title": f"Новые модели для AI Gateway: {len(candidates)}",
                    "text": text,
                    "wait_seconds": 0,
                },
                headers={"Authorization": f"Bearer {key}"},
                timeout=15,
            )
            data = response.json()
            return response.status_code == 200 and data.get("ok") is True
        except (httpx.HTTPError, ValueError, AttributeError) as exc:
            logger.warning("owner notification failed: %s", type(exc).__name__)
            return False


class DiscoveryService:
    def __init__(
        self,
        sources: list[DiscoverySource],
        registry_store: RegistryStore,
        candidates: CandidateStore,
        client: httpx.AsyncClient,
        notifier: OwnerNotifier | None = None,
    ) -> None:
        self.sources = sources
        self.registry_store = registry_store
        self.candidates = candidates
        self.client = client
        self.notifier = notifier or OwnerNotifier(client)
        self._scan_lock = asyncio.Lock()

    @classmethod
    def from_files(
        cls,
        sources_path: str | Path,
        candidates_path: str | Path,
        registry_store: RegistryStore,
        client: httpx.AsyncClient,
    ) -> "DiscoveryService":
        raw = yaml.safe_load(Path(sources_path).read_text(encoding="utf-8")) or {}
        sources = [DiscoverySource.model_validate(item) for item in raw.get("sources", [])]
        return cls(sources, registry_store, CandidateStore(candidates_path), client)

    async def scan(self) -> dict[str, Any]:
        async with self._scan_lock:
            return await self._scan_locked()

    async def _scan_locked(self) -> dict[str, Any]:
        new_candidates: list[Candidate] = []
        source_results: list[dict[str, Any]] = []
        known = {(model.base_url, model.upstream_model) for model in self.registry_store.registry.enabled_models}
        existing_candidates = {item.id for item in self.candidates.list()}
        for source in self.sources:
            if not source.enabled:
                continue
            if source.protocol == "claude_cli":
                try:
                    models = sorted({item.id for item in await ClaudeCli(source.cli_command or "claude").list_models()})
                except ClaudeCliError as exc:
                    source_results.append({"source": source.id, "status": "unavailable", "error": type(exc).__name__})
                    continue
            elif source.protocol == "codex_cli":
                try:
                    models = sorted({item.id for item in await CodexCli(source.cli_command or "codex").list_models()})
                except CodexCliError as exc:
                    source_results.append({"source": source.id, "status": "unavailable", "error": type(exc).__name__})
                    continue
            else:
                headers = {"Accept": "application/json"}
                params = None
                if source.api_key_env:
                    key = os.environ.get(source.api_key_env)
                    if not key:
                        source_results.append({"source": source.id, "status": "missing_credential"})
                        continue
                    if source.protocol == "anthropic":
                        headers["x-api-key"] = key
                    else:
                        headers["Authorization"] = f"Bearer {key}"
                if source.protocol == "anthropic":
                    headers["anthropic-version"] = os.environ.get("ANTHROPIC_VERSION", "2023-06-01")
                    params = {"limit": 1000, "lifecycle": "active"}
                try:
                    response = await self.client.get(
                        f"{source.base_url.rstrip('/')}/models", headers=headers, params=params, timeout=5,
                    )
                    if response.status_code in {401, 403}:
                        source_results.append({"source": source.id, "status": "authentication_required"})
                        continue
                    response.raise_for_status()
                    data = response.json()
                except httpx.HTTPStatusError as exc:
                    source_results.append({"source": source.id, "status": "http_error", "http": exc.response.status_code})
                    continue
                except (httpx.HTTPError, ValueError) as exc:
                    source_results.append({"source": source.id, "status": "unavailable", "error": type(exc).__name__})
                    continue
                if not isinstance(data, dict):
                    source_results.append({"source": source.id, "status": "invalid_response"})
                    continue
                models = sorted({
                    item["id"] for item in data.get("data", [])
                    if isinstance(item, dict) and isinstance(item.get("id"), str)
                })
            added = 0
            for model in models:
                fingerprint = hashlib.sha256(f"{source.provider}|{source.base_url}|{model}".encode()).hexdigest()[:20]
                if (source.base_url, model) in known or fingerprint in existing_candidates:
                    continue
                candidate = Candidate(
                    id=fingerprint,
                    registry_id=f"auto-{fingerprint}",
                    provider=source.provider,
                    protocol=source.protocol,
                    source_id=source.id,
                    model=model,
                    base_url=source.base_url,
                    api_key_env=source.api_key_env,
                    cli_command=source.cli_command,
                    matrix_slot=source.matrix_slot,
                    capabilities=(
                        {"chat"} if source.protocol in {"anthropic", "claude_cli", "codex_cli"}
                        else {"embeddings"} if "embed" in model else {"chat"}
                    ),
                    discovery_status=(
                        "live_cli_catalog" if source.protocol in {"claude_cli", "codex_cli"}
                        else "live_http_available"
                    ),
                    first_seen_at=utc_now(),
                )
                self.candidates.add(candidate)
                existing_candidates.add(fingerprint)
                new_candidates.append(candidate)
                added += 1
            source_results.append({"source": source.id, "status": "available", "models": len(models), "new": added})
        notified = await self.notifier.notify(new_candidates) if new_candidates else False
        return {
            "sources": source_results,
            "new_candidates": [candidate.model_dump(mode="json") for candidate in new_candidates],
            "owner_notified": notified,
        }

    def record_validation(
        self,
        candidate_id: str,
        actor: str,
        payload: dict[str, Any],
    ) -> Candidate:
        try:
            validation = CandidateValidation.model_validate(payload)
        except ValueError as exc:
            raise GatewayError(
                422,
                "invalid_validation",
                "Validation requires a suite, explicit checks and numeric scores; passed requires every check to pass",
            ) from exc
        return self.candidates.record_validation(candidate_id, validation, actor)

    def approve(self, candidate_id: str, actor: str) -> ModelDefinition:
        candidate = self.candidates.get(candidate_id)
        if candidate.status != "pending":
            raise GatewayError(409, "candidate_already_decided", "The discovery candidate has already been decided")
        validation = candidate.validation
        if validation is None:
            raise GatewayError(
                409,
                "validation_required",
                "A recorded validation suite is required before the candidate can be approved",
            )
        if validation.status != "passed":
            raise GatewayError(
                409,
                "validation_failed",
                "A failed validation cannot be approved; run and record a passing suite first",
            )
        has_credential = not candidate.api_key_env or bool(os.environ.get(candidate.api_key_env))
        model = ModelDefinition(
            id=candidate.registry_id,
            enabled=candidate.discovery_status in {"live_http_available", "live_cli_catalog"} and has_credential,
            provider={
                "anthropic": "anthropic",
                "claude_cli": "claude_cli",
                "codex_cli": "codex_cli",
            }.get(candidate.protocol, "openai_compatible"),
            base_url=candidate.base_url,
            api_key_env=candidate.api_key_env,
            cli_command=candidate.cli_command,
            upstream_model=candidate.model,
            matrix_slot=candidate.matrix_slot,
            capabilities=candidate.capabilities,
            personal_data_allowed=False,
            quality_score=validation.quality_score,
            cost_score=validation.cost_score,
            speed_score=validation.speed_score,
            quota_score=validation.quota_score,
            context_tokens=validation.context_tokens,
            priority=40,
            timeout_seconds=(
                180 if candidate.protocol == "codex_cli"
                else 120 if candidate.protocol == "claude_cli"
                else 60 if candidate.matrix_slot == "local"
                else 30
            ),
        )
        self.registry_store.approve(model)
        self.candidates.decide(candidate_id, "approved", actor)
        return model

    def reject(self, candidate_id: str, actor: str) -> Candidate:
        candidate = self.candidates.get(candidate_id)
        if candidate.status != "pending":
            raise GatewayError(409, "candidate_already_decided", "The discovery candidate has already been decided")
        return self.candidates.decide(candidate_id, "rejected", actor)
