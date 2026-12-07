from __future__ import annotations

import json
from pathlib import Path

from app.registry import load_registry

ROOT = Path(__file__).resolve().parents[1]


def test_catalog_is_unique_and_has_explicit_evidence() -> None:
    catalog = json.loads((ROOT / "config/models.catalog.json").read_text(encoding="utf-8"))
    entries = catalog["entries"]
    assert catalog["summary"]["total_access_entries"] == len(entries) == 79
    assert len({entry["entry_id"] for entry in entries}) == len(entries)
    assert all(entry["status"] and entry["evidence"] for entry in entries)
    assert sum(entry["gateway_compatible"] for entry in entries) == 45
    assert sum(entry["gateway_enabled"] for entry in entries) == 1


def test_live_counts_match_discovery_snapshots() -> None:
    catalog = json.loads((ROOT / "config/models.catalog.json").read_text(encoding="utf-8"))
    by_status = catalog["summary"]["by_status"]
    assert by_status["live_http_available"] == 9
    assert by_status["live_account_catalog"] == 20
    assert by_status["live_public_catalog"] == 27
    assert by_status["cli_ready"] == 7
    assert by_status["unavailable"] == 3
    assert by_status["authentication_required"] == 1


def test_generated_registry_contains_only_compatible_entries() -> None:
    registry = load_registry(ROOT / "config/models.yaml")
    assert len(registry.models) == 45
    enabled = registry.enabled_models
    assert [model.id for model in enabled] == ["zvezda-google-gemma-4-26b-a4b"]
    assert enabled[0].upstream_model == "google/gemma-4-26b-a4b"
    assert enabled[0].base_url == "http://127.0.0.1:1235/v1"
    assert not enabled[0].personal_data_allowed
    private = next(model for model in registry.models if model.personal_data_allowed)
    assert private.id == "infra-host-gemma-4-26b-a4b"
    assert not private.enabled


def test_catalog_does_not_contain_secret_fields() -> None:
    raw = (ROOT / "config/models.catalog.json").read_text(encoding="utf-8")
    forbidden = ['"api_key"', '"token"', '"authorization"', '"secret"']
    assert all(field not in raw.lower() for field in forbidden)
