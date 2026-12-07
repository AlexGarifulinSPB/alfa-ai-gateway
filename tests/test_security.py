from __future__ import annotations

import pytest

from app.errors import GatewayError
from app.security import AuthManager, ClientIdentity


def test_anonymous_access_is_denied_by_default() -> None:
    with pytest.raises(GatewayError) as error:
        AuthManager({}).authenticate(None)
    assert error.value.status_code == 503


def test_anonymous_access_requires_explicit_opt_in() -> None:
    assert AuthManager({}, allow_anonymous=True).authenticate(None).name == "anonymous"


def test_invalid_environment_configuration_fails_closed(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("AI_GATEWAY_API_KEYS", "not-json")
    with pytest.raises(GatewayError) as error:
        AuthManager.from_env()
    assert error.value.code == "auth_configuration_error"


def test_short_keys_are_rejected(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("AI_GATEWAY_API_KEYS", '{"short":"client"}')
    with pytest.raises(GatewayError):
        AuthManager.from_env()


def test_valid_client_configuration(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("AI_GATEWAY_API_KEYS", '{"1234567890abcdef":{"client":"crm","requests_per_minute":10}}')
    identity = AuthManager.from_env().authenticate("Bearer 1234567890abcdef")
    assert identity == ClientIdentity("crm", 10)


def test_admin_role_is_explicit(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv(
        "AI_GATEWAY_API_KEYS",
        '{"1234567890abcdef":{"client":"owner","role":"admin"},"abcdef1234567890":{"client":"crm"}}',
    )
    auth = AuthManager.from_env()
    assert auth.authenticate("Bearer 1234567890abcdef").role == "admin"
    assert auth.authenticate("Bearer abcdef1234567890").role == "client"
