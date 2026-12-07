from __future__ import annotations

import asyncio
from contextlib import asynccontextmanager

import httpx
import pytest
import yaml

from app.claude_cli import ClaudeCli
from app.discovery import CandidateStore, DiscoveryService, DiscoverySource
from app.main import create_app
from app.registry import Registry
from app.registry_store import RegistryStore
from app.security import AuthManager, ClientIdentity

from conftest import response_for

ADMIN_KEY = "admin-key-1234567890"
CLIENT_KEY = "client-key-1234567890"
ADMIN = {"Authorization": f"Bearer {ADMIN_KEY}"}
CLIENT = {"Authorization": f"Bearer {CLIENT_KEY}"}


class RecordingNotifier:
    def __init__(self) -> None:
        self.calls = []

    async def notify(self, candidates) -> bool:
        self.calls.append(list(candidates))
        return True


@asynccontextmanager
async def running_discovery(
    tmp_path,
    handler,
    source: DiscoverySource | None = None,
    base_registry: Registry | None = None,
):
    base_path = tmp_path / "models.yaml"
    approved_path = tmp_path / "models.approved.yaml"
    base_path.write_text(yaml.safe_dump((base_registry or Registry()).model_dump(mode="json")), encoding="utf-8")
    store = RegistryStore.from_paths(base_path, approved_path)
    upstream = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    notifier = RecordingNotifier()
    service = DiscoveryService(
        [source or DiscoverySource(id="test", provider="test", base_url="http://source.test/v1", matrix_slot="local")],
        store,
        CandidateStore(tmp_path / "candidates.json"),
        upstream,
        notifier,
    )
    auth = AuthManager({
        ADMIN_KEY: ClientIdentity("owner", role="admin"),
        CLIENT_KEY: ClientIdentity("crm"),
    })
    app = create_app(
        auth=auth,
        http_client=upstream,
        registry_store=store,
        discovery=service,
        discovery_enabled=False,
    )
    client = httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://gateway.test")
    try:
        yield client, store, notifier, approved_path
    finally:
        await client.aclose()
        await upstream.aclose()


def source_handler(calls: list[tuple[str, str]]):
    def handle(request: httpx.Request) -> httpx.Response:
        calls.append((request.method, request.url.path))
        if request.method == "GET" and request.url.path == "/v1/models":
            return httpx.Response(200, json={"data": [{"id": "new-model"}]})
        return response_for(request)
    return handle


def validation_payload(**overrides):
    payload = {
        "suite": "gateway-battle-v1",
        "status": "passed",
        "checks": {"connectivity": True, "json_exact": True, "tool_call": True},
        "quality_score": 91,
        "cost_score": 100,
        "speed_score": 82,
        "quota_score": 100,
        "context_tokens": 16384,
        "latency_ms": 450,
        "details": {"source": "test-benchmark"},
    }
    payload.update(overrides)
    return payload


async def record_passed_validation(client: httpx.AsyncClient, candidate_id: str) -> None:
    response = await client.post(
        f"/v1/discovery/candidates/{candidate_id}/validation",
        json=validation_payload(),
        headers=ADMIN,
    )
    assert response.status_code == 200
    assert response.json()["candidate"]["validation"]["status"] == "passed"
    assert response.json()["candidate"]["validated_by"] == "owner"


@pytest.mark.asyncio
async def test_discovery_requires_approval_and_persists(tmp_path) -> None:
    calls: list[tuple[str, str]] = []
    async with running_discovery(tmp_path, source_handler(calls)) as (client, store, notifier, approved_path):
        forbidden = await client.post("/v1/discovery/scan", headers=CLIENT)
        assert forbidden.status_code == 403
        assert calls == []

        scanned = await client.post("/v1/discovery/scan", headers=ADMIN)
        assert scanned.status_code == 200
        assert scanned.json()["owner_notified"] is True
        candidate = scanned.json()["new_candidates"][0]
        assert candidate["status"] == "pending"
        assert candidate["validation"] is None
        assert len(notifier.calls) == 1

        model_id = candidate["registry_id"]
        before = await client.post(
            "/v1/chat/completions",
            json={"model": model_id, "messages": [{"role": "user", "content": "hello"}]},
            headers=CLIENT,
        )
        assert before.status_code == 404

        repeated = await client.post("/v1/discovery/scan", headers=ADMIN)
        assert repeated.json()["new_candidates"] == []
        assert len(notifier.calls) == 1

        denied = await client.post(f"/v1/discovery/candidates/{candidate['id']}/approve", headers=CLIENT)
        assert denied.status_code == 403
        unvalidated = await client.post(f"/v1/discovery/candidates/{candidate['id']}/approve", headers=ADMIN)
        assert unvalidated.status_code == 409
        assert unvalidated.json()["error"]["code"] == "validation_required"
        assert not approved_path.exists()

        await record_passed_validation(client, candidate["id"])
        approved = await client.post(f"/v1/discovery/candidates/{candidate['id']}/approve", headers=ADMIN)
        assert approved.status_code == 200
        assert approved.json()["model"]["enabled"] is True
        assert approved.json()["model"]["personal_data_allowed"] is False
        assert approved.json()["model"]["quality_score"] == 91
        assert approved.json()["model"]["speed_score"] == 82
        assert approved.json()["model"]["context_tokens"] == 16384
        assert approved_path.is_file()

        listed = await client.get("/v1/models", headers=CLIENT)
        assert model_id in {item["id"] for item in listed.json()["data"]}
        answered = await client.post(
            "/v1/chat/completions",
            json={"model": model_id, "messages": [{"role": "user", "content": "hello"}]},
            headers=CLIENT,
        )
        assert answered.status_code == 200
        assert answered.headers["X-AI-Gateway-Model"] == model_id

        reloaded = RegistryStore.from_paths(store.base_path, approved_path)
        enabled = reloaded.registry.get_enabled(model_id)
        assert enabled is not None
        assert enabled.quality_score == 91
        saved = await client.get("/v1/discovery/candidates?status=all", headers=ADMIN)
        assert saved.json()["data"][0]["validation"]["suite"] == "gateway-battle-v1"
        assert saved.json()["data"][0]["validated_by"] == "owner"
        duplicate = await client.post(f"/v1/discovery/candidates/{candidate['id']}/approve", headers=ADMIN)
        assert duplicate.status_code == 409


@pytest.mark.asyncio
async def test_failed_or_inconsistent_validation_cannot_be_approved(tmp_path) -> None:
    calls: list[tuple[str, str]] = []
    async with running_discovery(tmp_path, source_handler(calls)) as (client, _, _, approved_path):
        scanned = await client.post("/v1/discovery/scan", headers=ADMIN)
        candidate = scanned.json()["new_candidates"][0]
        validation_url = f"/v1/discovery/candidates/{candidate['id']}/validation"

        inconsistent = await client.post(
            validation_url,
            json=validation_payload(checks={"connectivity": True, "json_exact": False}),
            headers=ADMIN,
        )
        assert inconsistent.status_code == 422
        assert inconsistent.json()["error"]["code"] == "invalid_validation"

        failed = await client.post(
            validation_url,
            json=validation_payload(status="failed", checks={"connectivity": True, "json_exact": False}),
            headers=ADMIN,
        )
        assert failed.status_code == 200
        assert failed.json()["candidate"]["validation"]["status"] == "failed"

        approved = await client.post(f"/v1/discovery/candidates/{candidate['id']}/approve", headers=ADMIN)
        assert approved.status_code == 409
        assert approved.json()["error"]["code"] == "validation_failed"
        assert not approved_path.exists()
        listed = await client.get("/v1/models", headers=CLIENT)
        assert candidate["registry_id"] not in {item["id"] for item in listed.json()["data"]}
        assert calls == [("GET", "/v1/models")]


@pytest.mark.asyncio
async def test_reject_is_persistent_and_not_rediscovered(tmp_path) -> None:
    calls: list[tuple[str, str]] = []
    async with running_discovery(tmp_path, source_handler(calls)) as (client, _, notifier, approved_path):
        scanned = await client.post("/v1/discovery/scan", headers=ADMIN)
        candidate = scanned.json()["new_candidates"][0]
        rejected = await client.post(f"/v1/discovery/candidates/{candidate['id']}/reject", headers=ADMIN)
        assert rejected.status_code == 200
        assert rejected.json()["candidate"]["status"] == "rejected"
        assert not approved_path.exists()

        repeated = await client.post("/v1/discovery/scan", headers=ADMIN)
        assert repeated.json()["new_candidates"] == []
        assert len(notifier.calls) == 1
        pending = await client.get("/v1/discovery/candidates", headers=ADMIN)
        assert pending.json()["data"] == []
        all_candidates = await client.get("/v1/discovery/candidates?status=all", headers=ADMIN)
        assert all_candidates.json()["data"][0]["status"] == "rejected"


@pytest.mark.asyncio
async def test_missing_credential_does_not_call_source(tmp_path) -> None:
    source = DiscoverySource(
        id="secure",
        provider="secure",
        base_url="http://secure.test/v1",
        api_key_env="MISSING_DISCOVERY_KEY",
    )
    calls: list[tuple[str, str]] = []
    async with running_discovery(tmp_path, source_handler(calls), source) as (client, _, _, _):
        scanned = await client.post("/v1/discovery/scan", headers=ADMIN)
        assert scanned.json()["sources"][0]["status"] == "missing_credential"
        assert scanned.json()["new_candidates"] == []
        assert calls == []


@pytest.mark.asyncio
async def test_claude_cli_candidate_needs_no_api_key_and_uses_login(
    tmp_path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    source = DiscoverySource(
        id="claude-cli",
        provider="anthropic",
        protocol="claude_cli",
        base_url="cli://claude-code",
        cli_command="claude",
        matrix_slot="claude_api",
    )
    calls: list[dict] = []

    async def fake_run(self, prompt=None, *, input_text=None, model=None, timeout=30):
        calls.append({"prompt": prompt, "input": input_text, "model": model})
        if prompt == "/model":
            return {
                "result": "Current model: `Sonnet 5.5 (default)`\n"
                "Available: sonnet, best, sonnet[1m], default, or a full model ID."
            }
        if prompt == "/model sonnet":
            return {"result": "Set model to `Sonnet 5.5` for this session only"}
        assert input_text == "System:\nBe precise\n\nUser:\nHello\n\nAssistant:"
        assert model == "claude-sonnet-5-5"
        return {
            "session_id": "cli-session",
            "result": "CLI answer",
            "modelUsage": {"claude-sonnet-5-5": {}},
            "usage": {"input_tokens": 9, "output_tokens": 3},
        }

    monkeypatch.setattr(ClaudeCli, "run", fake_run)
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)

    def unexpected_http(request: httpx.Request) -> httpx.Response:
        raise AssertionError("Claude CLI must not use the HTTP connector")

    async with running_discovery(tmp_path, unexpected_http, source) as (client, store, _, approved_path):
        scanned = await client.post("/v1/discovery/scan", headers=ADMIN)
        assert scanned.status_code == 200
        candidate = scanned.json()["new_candidates"][0]
        assert candidate["model"] == "claude-sonnet-5-5"
        assert candidate["protocol"] == "claude_cli"
        assert candidate["api_key_env"] is None

        await record_passed_validation(client, candidate["id"])
        approved = await client.post(f"/v1/discovery/candidates/{candidate['id']}/approve", headers=ADMIN)
        assert approved.status_code == 200
        assert approved.json()["model"]["enabled"] is True
        assert approved.json()["model"]["provider"] == "claude_cli"
        model_id = candidate["registry_id"]
        response = await client.post(
            "/v1/chat/completions",
            json={
                "model": model_id,
                "messages": [
                    {"role": "system", "content": "Be precise"},
                    {"role": "user", "content": "Hello"},
                ],
            },
            headers=CLIENT,
        )
        assert response.status_code == 200
        assert response.json()["choices"][0]["message"]["content"] == "CLI answer"
        assert response.json()["usage"]["total_tokens"] == 12
        reloaded = RegistryStore.from_paths(store.base_path, approved_path)
        assert reloaded.registry.get_enabled(model_id).cli_command == "claude"

    assert [call["prompt"] for call in calls] == ["/model", "/model sonnet", None]


@pytest.mark.asyncio
async def test_anthropic_candidate_uses_native_messages_api_after_approval(
    tmp_path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("ANTHROPIC_TEST_KEY", "claude-test-key")
    source = DiscoverySource(
        id="anthropic",
        provider="anthropic",
        protocol="anthropic",
        base_url="http://anthropic.test/v1",
        api_key_env="ANTHROPIC_TEST_KEY",
        matrix_slot="claude_api",
    )
    requests: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        assert request.headers["x-api-key"] == "claude-test-key"
        assert request.headers["anthropic-version"] == "2023-06-01"
        if request.method == "GET" and request.url.path == "/v1/models":
            assert request.url.params["lifecycle"] == "active"
            assert request.url.params["limit"] == "1000"
            return httpx.Response(200, json={"data": [{"id": "claude-new-test"}]})
        if request.method == "POST" and request.url.path == "/v1/messages":
            body = yaml.safe_load(request.content)
            assert body == {
                "model": "claude-new-test",
                "messages": [{"role": "user", "content": "first\nsecond"}],
                "max_tokens": 321,
                "system": "Be precise",
                "stop_sequences": ["DONE"],
            }
            return httpx.Response(200, json={
                "id": "msg_test",
                "model": "claude-new-test",
                "content": [{"type": "text", "text": "Claude answer"}],
                "stop_reason": "end_turn",
                "usage": {"input_tokens": 7, "output_tokens": 4},
            })
        raise AssertionError(f"unexpected request: {request.method} {request.url}")

    async with running_discovery(tmp_path, handler, source) as (client, store, _, approved_path):
        scanned = await client.post("/v1/discovery/scan", headers=ADMIN)
        candidate = scanned.json()["new_candidates"][0]
        assert candidate["protocol"] == "anthropic"
        assert candidate["capabilities"] == ["chat"]

        await record_passed_validation(client, candidate["id"])
        approved = await client.post(f"/v1/discovery/candidates/{candidate['id']}/approve", headers=ADMIN)
        assert approved.status_code == 200
        assert approved.json()["model"]["provider"] == "anthropic"
        model_id = candidate["registry_id"]
        response = await client.post(
            "/v1/chat/completions",
            json={
                "model": model_id,
                "messages": [
                    {"role": "system", "content": [{"type": "text", "text": "Be precise"}]},
                    {"role": "user", "content": "first"},
                    {"role": "user", "content": "second"},
                ],
                "max_completion_tokens": 321,
                "stop": "DONE",
            },
            headers=CLIENT,
        )
        assert response.status_code == 200
        assert response.json()["choices"][0]["message"]["content"] == "Claude answer"
        assert response.json()["choices"][0]["finish_reason"] == "stop"
        assert response.json()["usage"] == {"prompt_tokens": 7, "completion_tokens": 4, "total_tokens": 11}
        reloaded = RegistryStore.from_paths(store.base_path, approved_path)
        assert reloaded.registry.get_enabled(model_id).provider == "anthropic"

    assert [request.url.path for request in requests] == ["/v1/models", "/v1/messages"]


@pytest.mark.asyncio
async def test_background_discovery_runs_and_stops(monkeypatch: pytest.MonkeyPatch) -> None:
    class CountingDiscovery:
        def __init__(self) -> None:
            self.calls = 0

        async def scan(self):
            self.calls += 1
            return {"new_candidates": []}

    discovery = CountingDiscovery()
    upstream = httpx.AsyncClient(transport=httpx.MockTransport(lambda request: response_for(request)))
    app = create_app(
        registry=Registry(),
        auth=AuthManager({ADMIN_KEY: ClientIdentity("owner", role="admin")}),
        http_client=upstream,
        discovery=discovery,
        discovery_enabled=True,
    )
    monkeypatch.setenv("AI_GATEWAY_DISCOVERY_INITIAL_DELAY", "0")
    monkeypatch.setenv("AI_GATEWAY_DISCOVERY_INTERVAL_SECONDS", "3600")
    try:
        async with app.router.lifespan_context(app):
            await asyncio.sleep(0.05)
            assert discovery.calls == 1
    finally:
        await upstream.aclose()


@pytest.mark.asyncio
async def test_disabled_catalog_entry_is_rediscovered_without_being_enabled(tmp_path) -> None:
    disabled = Registry.model_validate({"models": [{
        "id": "known-disabled",
        "enabled": False,
        "provider": "openai_compatible",
        "base_url": "http://source.test/v1",
        "upstream_model": "new-model",
        "capabilities": ["chat"],
    }]})
    calls: list[tuple[str, str]] = []
    async with running_discovery(tmp_path, source_handler(calls), base_registry=disabled) as (client, store, _, _):
        scanned = await client.post("/v1/discovery/scan", headers=ADMIN)
        candidate = scanned.json()["new_candidates"][0]
        assert candidate["status"] == "pending"
        assert candidate["registry_id"] != "known-disabled"
        assert store.registry.get_enabled("known-disabled") is None
        assert store.registry.get_enabled(candidate["registry_id"]) is None
