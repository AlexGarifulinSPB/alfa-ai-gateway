from __future__ import annotations


class GatewayError(Exception):
    """Safe error that can be returned to an API client."""

    def __init__(self, status_code: int, code: str, message: str) -> None:
        super().__init__(message)
        self.status_code = status_code
        self.code = code
        self.message = message


class RegistryError(GatewayError):
    def __init__(self, message: str) -> None:
        super().__init__(503, "registry_error", message)


class UpstreamError(GatewayError):
    def __init__(
        self,
        status_code: int,
        code: str,
        message: str,
        *,
        retryable: bool,
        model_id: str,
    ) -> None:
        super().__init__(status_code, code, message)
        self.retryable = retryable
        self.model_id = model_id
