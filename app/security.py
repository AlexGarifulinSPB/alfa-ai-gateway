from __future__ import annotations

import hmac
import json
import os
import time
from collections import defaultdict, deque
from dataclasses import dataclass
from threading import Lock

from .errors import GatewayError


@dataclass(frozen=True)
class ClientIdentity:
    name: str
    requests_per_minute: int | None = None
    role: str = "client"


class AuthManager:
    def __init__(self, clients: dict[str, ClientIdentity], allow_anonymous: bool = False) -> None:
        self._clients = clients
        self._allow_anonymous = allow_anonymous
        self._requests: dict[str, deque[float]] = defaultdict(deque)
        self._lock = Lock()

    @classmethod
    def from_env(cls) -> "AuthManager":
        raw = os.environ.get("AI_GATEWAY_API_KEYS", "{}")
        try:
            parsed = json.loads(raw)
            if not isinstance(parsed, dict):
                raise ValueError("root must be an object")
            clients: dict[str, ClientIdentity] = {}
            for key, value in parsed.items():
                if not isinstance(key, str) or len(key) < 16:
                    raise ValueError("every API key must contain at least 16 characters")
                if isinstance(value, str):
                    clients[key] = ClientIdentity(value)
                elif isinstance(value, dict) and isinstance(value.get("client"), str):
                    quota = value.get("requests_per_minute")
                    if quota is not None and (not isinstance(quota, int) or quota < 1):
                        raise ValueError("requests_per_minute must be a positive integer")
                    role = value.get("role", "client")
                    if role not in {"client", "admin"}:
                        raise ValueError("role must be client or admin")
                    clients[key] = ClientIdentity(value["client"], quota, role)
                else:
                    raise ValueError("each key must map to a client name or client configuration")
        except (ValueError, TypeError, json.JSONDecodeError) as exc:
            raise GatewayError(503, "auth_configuration_error", "AI_GATEWAY_API_KEYS is invalid") from exc
        allow = os.environ.get("AI_GATEWAY_ALLOW_ANONYMOUS", "false").lower() == "true"
        return cls(clients, allow)

    def authenticate(self, authorization: str | None) -> ClientIdentity:
        if not self._clients:
            if self._allow_anonymous:
                return ClientIdentity("anonymous")
            raise GatewayError(503, "auth_not_configured", "API authentication is not configured")
        if not authorization or not authorization.startswith("Bearer "):
            raise GatewayError(401, "unauthorized", "A bearer API key is required")
        supplied = authorization.removeprefix("Bearer ").strip()
        for key, identity in self._clients.items():
            if hmac.compare_digest(supplied, key):
                self._check_quota(identity)
                return identity
        raise GatewayError(401, "unauthorized", "The bearer API key is invalid")

    def _check_quota(self, identity: ClientIdentity) -> None:
        if identity.requests_per_minute is None:
            return
        now = time.monotonic()
        with self._lock:
            requests = self._requests[identity.name]
            while requests and requests[0] <= now - 60:
                requests.popleft()
            if len(requests) >= identity.requests_per_minute:
                raise GatewayError(429, "quota_exceeded", "The client request quota is exceeded")
            requests.append(now)
