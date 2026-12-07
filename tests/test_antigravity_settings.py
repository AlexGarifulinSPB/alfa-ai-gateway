import json

import pytest

from scripts.antigravity_settings import merge_settings


def test_registers_gateway_aliases_without_keys_and_preserves_permissions():
    original = {"permissions": {"allow": ["mcp(local/*)"]}}
    result = merge_settings(original, ["claude-haiku", "auto"])
    assert result["permissions"] == original["permissions"]
    assert result["modelProvider"] == "gemini"
    assert "apiKey" not in json.dumps(result)
    models = result["customModelsConfig"]["customModels"]
    assert list(models) == ["claude-haiku", "auto"]
    assert models["claude-haiku"]["modelName"] == "gemini-api://claude-haiku"
    assert models["claude-haiku"]["modelFeatures"]["supportsToolCalls"] is True
    assert "customModelsConfig" not in original


@pytest.mark.parametrize("model_ids", [[], ["Claude-Haiku"], ["bad/model"], ["auto", "auto"]])
def test_rejects_empty_duplicate_or_unsafe_model_ids(model_ids):
    with pytest.raises(ValueError):
        merge_settings({}, model_ids)


def test_replaces_only_managed_custom_model_registration():
    original = {"model": "keep-me", "customModelsConfig": {"customModels": {"old": {}}}}
    result = merge_settings(original, ["cheap"])
    assert result["model"] == "keep-me"
    assert list(result["customModelsConfig"]["customModels"]) == ["cheap"]
