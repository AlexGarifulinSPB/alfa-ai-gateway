from __future__ import annotations

import os
from pathlib import Path
import uuid

import yaml

from .registry import ModelDefinition, Registry, load_registry


def merge_registries(base: Registry, approved: Registry) -> Registry:
    models = {model.id: model for model in base.models}
    models.update({model.id: model for model in approved.models})
    aliases = {name: list(values) for name, values in base.aliases.items()}
    for name, values in approved.aliases.items():
        aliases[name] = list(dict.fromkeys([*aliases.get(name, []), *values]))
    return Registry(models=list(models.values()), aliases=aliases)


class RegistryStore:
    def __init__(
        self,
        base_path: Path | None,
        approved_path: Path,
        registry: Registry,
    ) -> None:
        self.base_path = base_path
        self.approved_path = approved_path
        self.registry = registry

    @classmethod
    def from_paths(cls, base_path: str | Path, approved_path: str | Path) -> "RegistryStore":
        base = load_registry(base_path)
        approved = load_registry(approved_path) if Path(approved_path).is_file() else Registry()
        return cls(Path(base_path), Path(approved_path), merge_registries(base, approved))

    @classmethod
    def from_registry(cls, registry: Registry, approved_path: str | Path) -> "RegistryStore":
        return cls(None, Path(approved_path), registry)

    def approve(self, model: ModelDefinition) -> None:
        if any(existing.id == model.id for existing in self.registry.models):
            return
        try:
            raw = yaml.safe_load(self.approved_path.read_text(encoding="utf-8")) or {}
        except OSError:
            raw = {}
        if not isinstance(raw, dict):
            raise ValueError("approved registry root must be an object")
        models = raw.setdefault("models", [])
        if not isinstance(models, list):
            raise ValueError("approved registry models must be a list")
        models.append(model.model_dump(mode="json"))
        raw.setdefault("aliases", {})
        self.approved_path.parent.mkdir(parents=True, exist_ok=True)
        temporary = self.approved_path.with_name(f".{self.approved_path.name}.{uuid.uuid4().hex}.tmp")
        try:
            temporary.write_text(yaml.safe_dump(raw, allow_unicode=True, sort_keys=False), encoding="utf-8")
            os.replace(temporary, self.approved_path)
        finally:
            temporary.unlink(missing_ok=True)
        self.reload()

    def reload(self) -> None:
        if not self.base_path:
            raise RuntimeError("an in-memory registry cannot be reloaded from disk")
        base = load_registry(self.base_path)
        approved = load_registry(self.approved_path) if self.approved_path.is_file() else Registry()
        self.registry = merge_registries(base, approved)
