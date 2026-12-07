from __future__ import annotations

from contextlib import asynccontextmanager
from typing import Any, Callable

import httpx
import pytest

from app.main import create_app
from app.registry import ModelDefinition, Registry
from app.security import AuthManager, ClientIdentity

API_KEY = "test-key-1234567890"
AUTH = {"Authorization": f"Bearer {API_KEY}"}


def make_registry(**overrides: Any) -> Registry:
    local = ModelDefinition(
        id="local-gemma",
        base_url="http://local.test/v1",
        upstream_model="gemma-test",
        matrix_slot="local",
        capabilities={"chat"},
        personal_data_allowed=True,
        priority=10,
        quality_score=35,
        cost_score=100,
        speed_score=70,
        cost_model="free",
        input_cost_per_million=0,
        output_cost_per_million=0,
    )
    cloud = ModelDefinition(
        id="cloud-general",
        base_url="http://cloud.test/v1",
        api_key_env="CLOUD_TEST_KEY",
        upstream_model="cloud-upstream",
        matrix_slot="codex",
        capabilities={"chat", "embeddings"},
        personal_data_allowed=False,
        priority=20,
        quality_score=80,
        cost_score=60,
        speed_score=60,
        cost_model="subscription",
        input_cost_per_million=0,
        output_cost_per_million=0,
    )
    values = {
        "models": [local, cloud],
        "aliases": {"fast": ["cloud-general", "local-gemma"], "private": ["local-gemma"]},
    }
    values.update(overrides)
    return Registry(**values)


def response_for(request: httpx.Request, content: str = "ok") -> httpx.Response:
    return httpx.Response(
        200,
        json={
            "id": "chatcmpl-test",
            "object": "chat.completion",
            "created": 1,
            "model": "upstream-answer",
            "choices": [{"index": 0, "message": {"role": "assistant", "content": content}, "finish_reason": "stop"}],
        },
    )


@asynccontextmanager
async def running_gateway(
    handler: Callable[[httpx.Request], httpx.Response],
    registry: Registry | None = None,
    auth: AuthManager | None = None,
):
    upstream = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    app = create_app(
        registry=registry or make_registry(),
        auth=auth or AuthManager({API_KEY: ClientIdentity("tests")}),
        http_client=upstream,
    )
    client = httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://gateway.test")
    try:
        yield client
    finally:
        await client.aclose()
        await upstream.aclose()


@pytest.fixture
def chat_payload() -> dict[str, Any]:
    return {"model": "cloud-general", "messages": [{"role": "user", "content": "Write code"}]}
