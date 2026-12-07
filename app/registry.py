from __future__ import annotations

import os
import re
from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, field_validator

from .errors import RegistryError

_ENV_REFERENCE = re.compile(r"^\$\{([A-Za-z_][A-Za-z0-9_]*)\}$")
_MODEL_ID = re.compile(r"^[a-z0-9][a-z0-9._-]{0,79}$")


class ModelDefinition(BaseModel):
    model_config = ConfigDict(frozen=True)

    id: str
    enabled: bool = True
    provider: Literal["openai_compatible", "anthropic", "claude_cli", "codex_cli"] = "openai_compatible"
    base_url: str
    api_key_env: str | None = None
    cli_command: str | None = None
    upstream_model: str
    display_name: str | None = Field(default=None, min_length=1, max_length=120)
    matrix_slot: Literal["local", "claude_api", "codex", "kimi", "antigravity"] | None = None
    capabilities: set[Literal["chat", "embeddings"]]
    personal_data_allowed: bool = False
    priority: int = Field(default=100, ge=0, le=10_000)
    timeout_seconds: float = Field(default=30, gt=0, le=300)
    max_retries: int = Field(default=0, ge=0, le=2)
    quality_score: int = Field(default=60, ge=0, le=100)
    file_write_allowed: bool = True
    cost_score: int = Field(default=50, ge=0, le=100)
    speed_score: int = Field(default=50, ge=0, le=100)
    quota_score: int | None = Field(default=None, ge=0, le=100)
    context_tokens: int | None = Field(default=None, gt=0)
    cost_model: Literal["free", "subscription", "metered", "unknown"] = "unknown"
    input_cost_per_million: float | None = Field(default=None, ge=0)
    output_cost_per_million: float | None = Field(default=None, ge=0)

    @field_validator("id")
    @classmethod
    def validate_id(cls, value: str) -> str:
        if not _MODEL_ID.fullmatch(value):
            raise ValueError("model id must contain lowercase letters, digits, dots, underscores or dashes")
        return value

    @field_validator("base_url")
    @classmethod
    def validate_base_url(cls, value: str) -> str:
        value = value.rstrip("/")
        if not _ENV_REFERENCE.fullmatch(value) and not value.startswith(("http://", "https://", "cli://")):
            raise ValueError("base_url must use HTTP, HTTPS, CLI or an environment variable reference")
        return value


class Registry(BaseModel):
    models: list[ModelDefinition] = Field(default_factory=list)
    aliases: dict[str, list[str]] = Field(default_factory=dict)

    def model_post_init(self, __context: Any) -> None:
        by_id = {model.id: model for model in self.models}
        if len(by_id) != len(self.models):
            raise ValueError("duplicate model id")
        for alias, model_ids in self.aliases.items():
            if not _MODEL_ID.fullmatch(alias):
                raise ValueError(f"invalid alias: {alias}")
            unknown = set(model_ids) - set(by_id)
            if unknown:
                raise ValueError(f"alias {alias} references unknown models: {sorted(unknown)}")

    @property
    def enabled_models(self) -> list[ModelDefinition]:
        return [model for model in self.models if model.enabled]

    def get_enabled(self, model_id: str) -> ModelDefinition | None:
        return next((model for model in self.enabled_models if model.id == model_id), None)


def _resolve_enabled_endpoints(document: dict[str, Any]) -> dict[str, Any]:
    for model in document.get("models", []):
        if not model.get("enabled", True):
            continue
        value = model.get("base_url", "")
        match = _ENV_REFERENCE.fullmatch(value)
        if match:
            variable = match.group(1)
            resolved = os.environ.get(variable)
            if not resolved:
                raise RegistryError(f"environment variable {variable} is required for enabled model {model.get('id')}")
            model["base_url"] = resolved
    return document


def load_registry(path: str | Path) -> Registry:
    registry_path = Path(path)
    try:
        raw = yaml.safe_load(registry_path.read_text(encoding="utf-8")) or {}
    except OSError as exc:
        raise RegistryError(f"cannot read model registry: {registry_path}") from exc
    except yaml.YAMLError as exc:
        raise RegistryError("model registry is not valid YAML") from exc
    if not isinstance(raw, dict):
        raise RegistryError("model registry root must be an object")
    try:
        return Registry.model_validate(_resolve_enabled_endpoints(raw))
    except ValueError as exc:
        raise RegistryError(f"invalid model registry: {exc}") from exc
