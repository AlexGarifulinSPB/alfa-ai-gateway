from __future__ import annotations

import asyncio

import httpx
import pytest

from app.security import AuthManager, ClientIdentity

from conftest import API_KEY, AUTH, make_registry, response_for, running_gateway


@pytest.mark.asyncio
async def test_health_is_public_but_models_require_auth() -> None:
    async with running_gateway(lambda request: response_for(request)) as client:
        assert (await client.get("/health")).status_code == 200
        assert (await client.get("/v1/models")).status_code == 401
        assert (await client.get("/v1/models", headers={"Authorization": "Bearer wrong"})).status_code == 401
        response = await client.get("/v1/models", headers=AUTH)
        assert response.status_code == 200
        ids = {item["id"] for item in response.json()["data"]}
        assert {"local-gemma", "cloud-general", "auto", "private", "fast"} <= ids


@pytest.mark.asyncio
async def test_explicit_chat_uses_only_selected_model(monkeypatch: pytest.MonkeyPatch, chat_payload) -> None:
    monkeypatch.setenv("CLOUD_TEST_KEY", "cloud-secret")
    calls: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        calls.append(request)
        return response_for(request)

    async with running_gateway(handler) as client:
        response = await client.post("/v1/chat/completions", json=chat_payload, headers=AUTH)
    assert response.status_code == 200
    assert response.headers["X-AI-Gateway-Model"] == "cloud-general"
    assert response.json()["model"] == "upstream-answer"
    assert len(calls) == 1
    assert calls[0].url.host == "cloud.test"
    assert calls[0].headers["Authorization"] == "Bearer cloud-secret"


@pytest.mark.asyncio
async def test_auto_falls_back_after_temporary_failure() -> None:
    calls: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        calls.append(request.url.host)
        if request.url.host == "local.test":
            return httpx.Response(503, text="provider detail must not leak")
        return response_for(request)

    payload = {"model": "auto", "messages": [{"role": "user", "content": "classify fields"}]}
    async with running_gateway(handler) as client:
        response = await client.post("/v1/chat/completions", json=payload, headers=AUTH)
    assert response.status_code == 200
    assert response.headers["X-AI-Gateway-Model"] == "cloud-general"
    assert response.headers["X-AI-Gateway-Attempts"] == "2"
    assert calls == ["local.test", "cloud.test"]
    assert "provider detail" not in response.text


@pytest.mark.asyncio
async def test_personal_data_auto_never_calls_cloud() -> None:
    calls: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        calls.append(request.url.host)
        return response_for(request)

    payload = {
        "model": "auto",
        "messages": [{"role": "user", "content": "Разбери персональные данные клиента"}],
    }
    async with running_gateway(handler) as client:
        response = await client.post("/v1/chat/completions", json=payload, headers=AUTH)
    assert response.status_code == 200
    assert response.headers["X-AI-Gateway-Model"] == "local-gemma"
    assert calls == ["local.test"]


@pytest.mark.asyncio
async def test_personal_classification_overrides_auto_order() -> None:
    calls: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        calls.append(request.url.host)
        return response_for(request)

    payload = {"model": "auto", "messages": [{"role": "user", "content": "ordinary request"}]}
    headers = {**AUTH, "X-Data-Classification": "personal"}
    async with running_gateway(handler) as client:
        response = await client.post("/v1/chat/completions", json=payload, headers=headers)
    assert response.status_code == 200
    assert calls == ["local.test"]


@pytest.mark.asyncio
async def test_explicit_external_model_rejects_personal_data_without_network(chat_payload) -> None:
    calls: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        calls.append(request)
        return response_for(request)

    chat_payload["messages"][0]["content"] = "Паспорт 4500 123456"
    async with running_gateway(handler) as client:
        response = await client.post("/v1/chat/completions", json=chat_payload, headers=AUTH)
    assert response.status_code == 403
    assert response.json()["error"]["code"] == "personal_data_forbidden"
    assert calls == []


@pytest.mark.asyncio
async def test_explicit_model_has_no_silent_fallback(chat_payload) -> None:
    calls: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        calls.append(request.url.host)
        return httpx.Response(503)

    async with running_gateway(handler) as client:
        response = await client.post("/v1/chat/completions", json=chat_payload, headers=AUTH)
    assert response.status_code == 503
    assert calls == ["cloud.test"]


@pytest.mark.asyncio
async def test_non_retryable_upstream_error_does_not_fall_back(chat_payload) -> None:
    calls: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        calls.append(request.url.host)
        return httpx.Response(400, text="sensitive provider response")

    chat_payload["model"] = "fast"
    async with running_gateway(handler) as client:
        response = await client.post("/v1/chat/completions", json=chat_payload, headers=AUTH)
    assert response.status_code == 400
    assert calls == ["cloud.test"]
    assert "sensitive provider response" not in response.text


@pytest.mark.asyncio
async def test_embeddings() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json={"object": "list", "data": [{"embedding": [0.1], "index": 0}], "model": "embed-test"})

    async with running_gateway(handler) as client:
        embedded = await client.post(
            "/v1/embeddings",
            json={"model": "cloud-general", "input": "hello"},
            headers=AUTH,
        )
    assert embedded.status_code == 200
    assert embedded.json()["data"][0]["embedding"] == [0.1]


@pytest.mark.asyncio
async def test_per_client_quota() -> None:
    auth = AuthManager({API_KEY: ClientIdentity("limited", requests_per_minute=1)})
    async with running_gateway(lambda request: response_for(request), auth=auth) as client:
        first = await client.get("/v1/models", headers=AUTH)
        second = await client.get("/v1/models", headers=AUTH)
    assert first.status_code == 200
    assert second.status_code == 429
    assert second.json()["error"]["code"] == "quota_exceeded"


@pytest.mark.asyncio
async def test_request_id_is_safe_and_preserved(chat_payload) -> None:
    async with running_gateway(lambda request: response_for(request)) as client:
        response = await client.post(
            "/v1/chat/completions",
            json=chat_payload,
            headers={**AUTH, "X-Request-ID": "crm.request-42"},
        )
    assert response.headers["X-Request-ID"] == "crm.request-42"


@pytest.mark.asyncio
async def test_local_gpu_is_serialized_without_blocking_cloud_models() -> None:
    """Given concurrent requests, When local and cloud models run, Then only the shared GPU is serialized."""
    active = {"local": 0, "cloud": 0}
    maximum = {"local": 0, "cloud": 0}

    async def handler(request: httpx.Request) -> httpx.Response:
        group = "local" if request.url.host == "local.test" else "cloud"
        active[group] += 1
        maximum[group] = max(maximum[group], active[group])
        try:
            await asyncio.sleep(0.03)
            return response_for(request)
        finally:
            active[group] -= 1

    async with running_gateway(handler) as client:
        local_responses = await asyncio.gather(*(
            client.post(
                "/v1/chat/completions",
                json={"model": "local-gemma", "messages": [{"role": "user", "content": "classify fields"}]},
                headers=AUTH,
            )
            for _ in range(3)
        ))
        cloud_responses = await asyncio.gather(*(
            client.post(
                "/v1/chat/completions",
                json={"model": "cloud-general", "messages": [{"role": "user", "content": "Write code"}]},
                headers=AUTH,
            )
            for _ in range(2)
        ))
    assert all(response.status_code == 200 for response in local_responses)
    assert all(response.status_code == 200 for response in cloud_responses)
    assert maximum["local"] == 1
    assert maximum["cloud"] == 2
