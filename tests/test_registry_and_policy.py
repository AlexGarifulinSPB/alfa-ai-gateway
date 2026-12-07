from __future__ import annotations

import pytest

from app.errors import GatewayError, RegistryError
from app.pdn import contains_personal_data
from app.registry import load_registry
from app.routing import Router

from conftest import make_registry


@pytest.mark.parametrize(
    "text",
    [
        "персональные данные клиента",
        "СНИЛС 123-456-789 00",
        "паспорт 4500 123456",
        "Позвоните +7 916 123-45-67",
        "mail@example.ru",
    ],
)
def test_personal_data_detection(text: str) -> None:
    assert contains_personal_data({"messages": [{"content": text}]})


@pytest.mark.parametrize(
    "text",
    [
        "логи без секретов и ПДн",
        "проверка ПДн РФ перед выбором серверной площадки",
        "требования 152-ФЗ",
        "поле СНИЛС без значения",
    ],
)
def test_personal_data_policy_mentions_are_not_personal_data(text: str) -> None:
    assert not contains_personal_data({"messages": [{"role": "system", "content": text}]})


def test_public_classification_does_not_override_detection() -> None:
    assert contains_personal_data({"input": "mail@example.ru"}, "public")


def test_auto_uses_matrix_for_engineering() -> None:
    candidates = Router(make_registry()).candidates(
        "auto", "chat", personal_data=False, prompt="Write and review application code"
    )
    assert candidates[0].id == "cloud-general"


def test_explicit_capability_is_checked() -> None:
    with pytest.raises(GatewayError) as error:
        Router(make_registry()).candidates(
            "local-gemma", "embeddings", personal_data=False, prompt=""
        )
    assert error.value.status_code == 400
    assert error.value.code == "capability_not_supported"


def test_enabled_model_requires_environment(tmp_path) -> None:
    path = tmp_path / "models.yaml"
    path.write_text(
        "models:\n"
        "  - id: test\n"
        "    base_url: ${MISSING_TEST_ENDPOINT}\n"
        "    upstream_model: test\n"
        "    capabilities: [chat]\n",
        encoding="utf-8",
    )
    with pytest.raises(RegistryError) as error:
        load_registry(path)
    assert "MISSING_TEST_ENDPOINT" in error.value.message


def test_disabled_model_can_wait_for_configuration(tmp_path) -> None:
    path = tmp_path / "models.yaml"
    path.write_text(
        "models:\n"
        "  - id: test\n"
        "    enabled: false\n"
        "    base_url: ${MISSING_TEST_ENDPOINT}\n"
        "    upstream_model: test\n"
        "    capabilities: [chat]\n",
        encoding="utf-8",
    )
    registry = load_registry(path)
    assert registry.enabled_models == []
