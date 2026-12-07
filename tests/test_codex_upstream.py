from __future__ import annotations

import json

import httpx
import pytest
import yaml

from app.codex_cli import CodexCli, CodexCliError, CodexModel
from app.discovery import CandidateStore, DiscoveryService, DiscoverySource
from app.errors import GatewayError, UpstreamError
from app.gateway import OpenAICompatibleAdapter
from app.registry import ModelDefinition, Registry
from app.registry_store import RegistryStore


@pytest.mark.asyncio
async def test_catalog_keeps_only_supported_public_models(monkeypatch: pytest.MonkeyPatch) -> None:
    async def fake_execute(self, args, *, input_text=None, timeout):
        assert args == ["debug", "models"]
        assert input_text is None
        assert timeout == 20
        return json.dumps({"models": [
            {"slug": "gpt-6-luna", "display_name": "GPT-6 Luna", "supported_in_api": True, "context_window": 272000},
            {"slug": "gpt-6-sol", "supported_in_api": False},
            {"slug": "gpt-old", "supported_in_api": True, "deprecated": True},
            {"slug": "codex-auto-review", "supported_in_api": True},
            {"slug": "INVALID", "supported_in_api": True},
        ]}).encode()

    monkeypatch.setattr(CodexCli, "_execute", fake_execute)
    models = await CodexCli().list_models()
    assert models == [CodexModel(id="gpt-6-luna", alias="gpt-6-luna", label="GPT-6 Luna", context_tokens=272000)]


@pytest.mark.asyncio
async def test_exec_is_isolated_and_prompt_uses_stdin(monkeypatch: pytest.MonkeyPatch) -> None:
    captured = {}

    async def fake_execute(self, args, *, input_text=None, timeout):
        captured.update(args=args, input_text=input_text, timeout=timeout)
        events = [
            {"type": "thread.started", "thread_id": "thread-test"},
            {"type": "turn.started"},
            {"type": "item.completed", "item": {"type": "agent_message", "text": "CODEX_GATEWAY_OK"}},
            {"type": "turn.completed", "usage": {"input_tokens": 17, "output_tokens": 3}},
        ]
        return "\n".join(json.dumps(event) for event in events).encode()

    monkeypatch.setattr(CodexCli, "_execute", fake_execute)
    monkeypatch.setenv("AI_GATEWAY_CODEX_WORKDIR", "/tmp")
    data = await CodexCli().run(input_text="Reply exactly: CODEX_GATEWAY_OK", model="gpt-6-luna", timeout=180)

    assert captured == {
        "args": [
            "-a", "never", "exec", "--ephemeral", "--ignore-user-config", "--ignore-rules",
            "--skip-git-repo-check", "--sandbox", "read-only", "-C", "/tmp",
            "-m", "gpt-6-luna", "--json", "-",
        ],
        "input_text": "Reply exactly: CODEX_GATEWAY_OK",
        "timeout": 180,
    }
    assert "Reply exactly" not in captured["args"]
    assert data == {
        "result": "CODEX_GATEWAY_OK",
        "usage": {"input_tokens": 17, "output_tokens": 3},
        "thread_id": "thread-test",
    }


@pytest.mark.asyncio
async def test_exec_rejects_jsonl_without_agent_message(monkeypatch: pytest.MonkeyPatch) -> None:
    async def fake_execute(self, args, *, input_text=None, timeout):
        return b'{"type":"turn.completed","usage":{"input_tokens":2,"output_tokens":0}}'

    monkeypatch.setattr(CodexCli, "_execute", fake_execute)
    with pytest.raises(CodexCliError, match="no agent message"):
        await CodexCli().run(input_text="test", model="gpt-6-luna")


@pytest.mark.asyncio
async def test_adapter_returns_openai_completion(monkeypatch: pytest.MonkeyPatch) -> None:
    captured = {}

    async def fake_run(self, *, input_text, model, timeout=180):
        captured.update(input_text=input_text, model=model, timeout=timeout)
        return {
            "result": "Codex answer",
            "usage": {"input_tokens": 11, "output_tokens": 4},
            "thread_id": "thread-openai",
        }

    monkeypatch.setattr(CodexCli, "run", fake_run)
    model = ModelDefinition(
        id="codex-luna",
        provider="codex_cli",
        base_url="cli://codex-cli",
        cli_command="codex",
        upstream_model="gpt-6-luna",
        capabilities={"chat"},
        timeout_seconds=180,
    )
    async with httpx.AsyncClient() as client:
        response = await OpenAICompatibleAdapter(client).request(model, "chat", {"messages": [
            {"role": "system", "content": "Be precise"},
            {"role": "user", "content": "Hello"},
        ]})

    assert captured == {
        "input_text": "System:\nBe precise\n\nUser:\nHello\n\nAssistant:",
        "model": "gpt-6-luna",
        "timeout": 180,
    }
    assert response["id"] == "thread-openai"
    assert response["model"] == "gpt-6-luna"
    assert response["choices"][0]["message"] == {"role": "assistant", "content": "Codex answer"}
    assert response["usage"] == {"prompt_tokens": 11, "completion_tokens": 4, "total_tokens": 15}


@pytest.mark.asyncio
async def test_adapter_hides_cli_error_details(monkeypatch: pytest.MonkeyPatch) -> None:
    async def fake_run(self, *, input_text, model, timeout=180):
        raise CodexCliError("private stderr must not escape")

    monkeypatch.setattr(CodexCli, "run", fake_run)
    model = ModelDefinition(
        id="codex-luna",
        provider="codex_cli",
        base_url="cli://codex-cli",
        upstream_model="gpt-6-luna",
        capabilities={"chat"},
    )
    async with httpx.AsyncClient() as client:
        with pytest.raises(UpstreamError) as caught:
            await OpenAICompatibleAdapter(client).request(
                model, "chat", {"messages": [{"role": "user", "content": "Hello"}]},
            )
    assert caught.value.status_code == 503
    assert caught.value.code == "codex_cli_unavailable"
    assert caught.value.retryable is True
    assert "private stderr" not in caught.value.message


@pytest.mark.asyncio
async def test_discovery_requires_validation_and_approves_codex_provider(
    tmp_path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    async def fake_list_models(self):
        return [CodexModel(id="gpt-6-luna", alias="gpt-6-luna", label="GPT-6 Luna", context_tokens=272000)]

    monkeypatch.setattr(CodexCli, "list_models", fake_list_models)
    base_path = tmp_path / "models.yaml"
    approved_path = tmp_path / "models.approved.yaml"
    base_path.write_text(yaml.safe_dump(Registry().model_dump(mode="json")), encoding="utf-8")
    store = RegistryStore.from_paths(base_path, approved_path)

    class NoNotification:
        async def notify(self, candidates):
            return False

    async with httpx.AsyncClient() as client:
        service = DiscoveryService(
            [DiscoverySource(
                id="codex-cli",
                provider="openai",
                protocol="codex_cli",
                base_url="cli://codex-cli",
                cli_command="codex",
                matrix_slot="codex",
            )],
            store,
            CandidateStore(tmp_path / "candidates.json"),
            client,
            NoNotification(),
        )
        scanned = await service.scan()
        assert scanned["sources"] == [{"source": "codex-cli", "status": "available", "models": 1, "new": 1}]
        candidate = scanned["new_candidates"][0]
        assert candidate["status"] == "pending"
        assert candidate["protocol"] == "codex_cli"
        assert store.registry.models == []

        with pytest.raises(GatewayError) as caught:
            service.approve(candidate["id"], "owner")
        assert caught.value.code == "validation_required"

        service.record_validation(candidate["id"], "owner", {
            "suite": "codex-smoke-v1",
            "status": "passed",
            "checks": {"exact_answer": True, "json_exact": True},
            "quality_score": 90,
            "cost_score": 80,
            "speed_score": 70,
            "context_tokens": 272000,
        })
        approved = service.approve(candidate["id"], "owner")

    assert approved.provider == "codex_cli"
    assert approved.cli_command == "codex"
    assert approved.timeout_seconds == 180
    assert approved.context_tokens == 272000
    assert approved.personal_data_allowed is False
    assert approved.enabled is True
    assert store.registry.get_enabled(candidate["registry_id"]) == approved
