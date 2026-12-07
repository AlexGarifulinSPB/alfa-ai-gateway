from __future__ import annotations

import httpx
import pytest

from app.errors import GatewayError
from app.registry import ModelDefinition, Registry, load_registry
from app.routing import Router
from app.scoring import score_model

from conftest import AUTH, make_registry, response_for, running_gateway


def test_local_wins_simple_extraction_but_cloud_remains_fallback() -> None:
    evaluation = Router(make_registry()).evaluate(
        "auto", "chat", personal_data=False, prompt="classify fields", max_output_tokens=100,
    )
    assert [model.id for model in evaluation.candidates] == ["local-gemma", "cloud-general"]
    assert evaluation.report["candidates"][0]["score"] == 90.0
    assert evaluation.report["candidates"][1]["score"] == 80.0
    assert evaluation.report["candidates"][0]["estimated_cost_usd"] == 0
    assert evaluation.report["candidates"][0]["quota_known"] is False


def test_engineering_excludes_weak_model_and_returns_formula() -> None:
    evaluation = Router(make_registry()).evaluate(
        "auto", "chat", personal_data=False, prompt="Write and review application code",
    )
    assert evaluation.report["task"]["tier"] == "tier3_middle"
    assert [model.id for model in evaluation.candidates] == ["cloud-general"]
    assert evaluation.report["candidates"][0]["score"] == 80.0
    assert evaluation.report["candidates"][0]["components"] == {
        "quality_adequacy": 100.0,
        "cost": 60,
        "speed": 60,
        "quota": 50,
        "priority": 80,
    }
    excluded = next(item for item in evaluation.report["excluded"] if item["model_id"] == "local-gemma")
    assert "quality_below_required" in excluded["reasons"]
    assert "0.50*quality_adequacy" in evaluation.report["calculation"]["formula"]


def test_approved_catalog_selects_sonnet_for_architecture_without_model_call() -> None:
    registry = load_registry("config/models.approved.yaml")
    evaluation = Router(registry).evaluate(
        "auto", "chat", personal_data=False,
        prompt="Спроектируй архитектуру миграции БД и межсистемные trade-offs",
    )
    assert evaluation.report["task"]["tier"] == "tier4_senior"
    assert evaluation.report["selected_model"] == "auto-73b35c32e6b57af6a1a5"
    assert evaluation.report["candidates"][0]["upstream_model"] == "claude-sonnet-5-5"
    assert evaluation.report["candidates"][0]["score"] == 78.75


def test_metered_cost_and_context_are_calculated_explicitly() -> None:
    model = ModelDefinition(
        id="metered",
        base_url="https://metered.test/v1",
        upstream_model="metered",
        capabilities={"chat"},
        quality_score=80,
        context_tokens=1,
        cost_model="metered",
        input_cost_per_million=2,
        output_cost_per_million=6,
    )
    scored = score_model(
        model, tier="tier3_middle",
        tokens={"input_tokens": 2, "output_tokens": 100},
    )
    assert scored["estimated_cost_usd"] == 0.000604
    assert scored["pricing_configured"] is True
    assert scored["context_sufficient"] is False


@pytest.mark.asyncio
async def test_evaluation_endpoint_returns_scores_without_upstream_call() -> None:
    called = False

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal called
        called = True
        return response_for(request)

    async with running_gateway(handler) as client:
        response = await client.post(
            "/v1/routing/evaluate",
            json={"prompt": "classify fields", "max_output_tokens": 100},
            headers=AUTH,
        )
    assert response.status_code == 200
    assert called is False
    data = response.json()
    assert data["selected_model"] == "local-gemma"
    assert data["calculation"]["tokens"]["output_tokens"] == 100
    assert data["candidates"][0]["score"] == 90.0


@pytest.mark.asyncio
async def test_evaluation_personal_data_excludes_cloud() -> None:
    async with running_gateway(lambda request: response_for(request)) as client:
        response = await client.post(
            "/v1/routing/evaluate",
            json={"prompt": "ordinary request", "data_classification": "personal"},
            headers=AUTH,
        )
    assert response.status_code == 200
    data = response.json()
    assert [item["model_id"] for item in data["candidates"]] == ["local-gemma"]
    excluded = next(item for item in data["excluded"] if item["model_id"] == "cloud-general")
    assert "personal_data_forbidden" in excluded["reasons"]


@pytest.mark.asyncio
async def test_auto_response_exposes_selected_score_and_tier() -> None:
    async with running_gateway(lambda request: response_for(request)) as client:
        response = await client.post(
            "/v1/chat/completions",
            json={"model": "auto", "messages": [{"role": "user", "content": "Write application code"}]},
            headers=AUTH,
        )
    assert response.status_code == 200
    assert response.headers["X-AI-Gateway-Model"] == "cloud-general"
    assert response.headers["X-AI-Gateway-Score"] == "80.00"
    assert response.headers["X-AI-Gateway-Tier"] == "tier3_middle"



def test_file_write_policy_excludes_model_only_for_file_operations() -> None:
    """Given a weak Write model, When tools differ, Then ordinary chat remains available."""
    original = make_registry()
    denied = original.models[0].model_copy(update={"file_write_allowed": False})
    registry = Registry(models=[denied, original.models[1]], aliases=original.aliases)
    router = Router(registry)

    ordinary = router.evaluate("fast", "chat", personal_data=False, prompt="classify fields")
    assert ordinary.report["selected_model"] == "local-gemma"
    assert ordinary.report["task"]["file_write"] is False

    writing = router.evaluate("fast", "chat", personal_data=False, prompt="classify fields", file_write=True)
    assert writing.report["selected_model"] == "cloud-general"
    assert writing.report["task"]["file_write"] is True
    excluded = next(item for item in writing.report["excluded"] if item["model_id"] == "local-gemma")
    assert "file_write_not_allowed" in excluded["reasons"]

    with pytest.raises(GatewayError) as error:
        router.evaluate("local-gemma", "chat", personal_data=False, prompt="classify fields", file_write=True)
    assert error.value.code == "file_write_not_allowed"


@pytest.mark.asyncio
@pytest.mark.parametrize("tool", [
    {"type": "function", "function": {"name": "Write"}},
    {"type": "function", "name": "exec_command"},
])
async def test_write_tool_activates_policy_on_real_chat_request(tool: dict[str, object]) -> None:
    """Given Claude/Codex file tools, When routing executes, Then a denied model is not called."""
    original = make_registry()
    denied = original.models[0].model_copy(update={"file_write_allowed": False})
    registry = Registry(models=[denied, original.models[1]], aliases=original.aliases)
    async with running_gateway(lambda request: response_for(request), registry=registry) as client:
        response = await client.post(
            "/v1/chat/completions",
            json={
                "model": "fast",
                "messages": [{"role": "user", "content": "classify fields"}],
                "tools": [tool],
            },
            headers=AUTH,
        )
    assert response.status_code == 200
    assert response.headers["X-AI-Gateway-Model"] == "cloud-general"
