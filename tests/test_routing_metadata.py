from __future__ import annotations

import json
from pathlib import Path
import subprocess
import sys

import yaml


def test_metadata_migration_preserves_dynamic_models_aliases_and_backup(tmp_path: Path) -> None:
    target = tmp_path / "models.yaml"
    reference = tmp_path / "reference.yaml"
    backup = tmp_path / "backup.yaml"
    original = {
        "models": [
            {"id": "known", "enabled": True, "priority": 40, "custom": "preserved"},
            {"id": "dynamic", "enabled": True, "quality_score": 77},
        ],
        "aliases": {"custom": ["dynamic"]},
    }
    target.write_text(yaml.safe_dump(original, sort_keys=False), encoding="utf-8")
    original_bytes = target.read_bytes()
    reference.write_text(yaml.safe_dump({
        "models": [{
            "id": "known", "base_url": "http://127.0.0.1:1235/v1",
            "quality_score": 88, "cost_score": 55,
            "speed_score": 65, "cost_model": "subscription",
            "input_cost_per_million": 0, "output_cost_per_million": 0,
        }],
    }), encoding="utf-8")
    script = Path(__file__).resolve().parents[1] / "scripts" / "apply_routing_metadata.py"
    command = [sys.executable, str(script), str(target), str(reference), "--backup", str(backup)]
    first = subprocess.run(command, check=True, capture_output=True, text=True)
    assert json.loads(first.stdout)["models"] == ["known"]
    assert backup.read_bytes() == original_bytes
    migrated = yaml.safe_load(target.read_text(encoding="utf-8"))
    assert migrated["models"][0]["base_url"] == "http://127.0.0.1:1235/v1"
    assert migrated["models"][0]["quality_score"] == 88
    assert migrated["models"][0]["custom"] == "preserved"
    assert migrated["models"][1] == {"id": "dynamic", "enabled": True, "quality_score": 77}
    assert migrated["aliases"] == original["aliases"]

    content = target.read_bytes()
    second = subprocess.run(command, check=True, capture_output=True, text=True)
    assert json.loads(second.stdout)["status"] == "unchanged"
    assert target.read_bytes() == content
    assert backup.read_bytes() == original_bytes


def test_display_names_follow_upstream_for_dynamic_model_ids(tmp_path: Path) -> None:
    """Given a dynamic auto-ID, When deploying names, Then only display metadata changes."""
    target = tmp_path / "models.approved.yaml"
    reference = tmp_path / "reference.yaml"
    display_names = tmp_path / "model-display-names.yaml"
    backup = tmp_path / "backup.yaml"
    original = {
        "models": [{
            "id": "auto-dynamic",
            "upstream_model": "long-upstream-model",
            "quality_score": 77,
        }],
        "aliases": {"custom": ["auto-dynamic"]},
    }
    target.write_text(yaml.safe_dump(original, sort_keys=False), encoding="utf-8")
    reference.write_text(yaml.safe_dump({"models": []}), encoding="utf-8")
    display_names.write_text(
        yaml.safe_dump({"names": {"long-upstream-model": "Short Model Name"}}),
        encoding="utf-8",
    )
    original_bytes = target.read_bytes()
    script = Path(__file__).resolve().parents[1] / "scripts" / "apply_routing_metadata.py"
    command = [
        sys.executable,
        str(script),
        str(target),
        str(reference),
        "--backup",
        str(backup),
        "--display-names",
        str(display_names),
    ]
    first = subprocess.run(command, check=True, capture_output=True, text=True)
    assert json.loads(first.stdout)["models"] == ["auto-dynamic"]
    assert backup.read_bytes() == original_bytes
    migrated = yaml.safe_load(target.read_text(encoding="utf-8"))
    assert migrated["models"][0] == {
        **original["models"][0],
        "display_name": "Short Model Name",
    }
    assert migrated["aliases"] == original["aliases"]

    content = target.read_bytes()
    second = subprocess.run(command, check=True, capture_output=True, text=True)
    assert json.loads(second.stdout)["status"] == "unchanged"
    assert target.read_bytes() == content
    assert backup.read_bytes() == original_bytes



def test_file_write_policy_follows_upstream_and_is_idempotent(tmp_path: Path) -> None:
    """Given calibrated upstreams, When policy deploys, Then only file_write_allowed changes."""
    target = tmp_path / "models.approved.yaml"
    reference = tmp_path / "reference.yaml"
    policy = tmp_path / "file-write-policy.yaml"
    backup = tmp_path / "backup.yaml"
    original = {
        "models": [
            {"id": "auto-dynamic", "upstream_model": "calibrated-weak", "quality_score": 100},
            {"id": "auto-strong", "upstream_model": "calibrated-strong", "quality_score": 88},
        ],
        "aliases": {"local-agent": ["auto-dynamic", "auto-strong"]},
    }
    target.write_text(yaml.safe_dump(original, sort_keys=False), encoding="utf-8")
    original_bytes = target.read_bytes()
    reference.write_text(yaml.safe_dump({"models": []}), encoding="utf-8")
    policy.write_text(yaml.safe_dump({"file_write": {
        "calibrated-weak": False,
        "calibrated-strong": True,
    }}), encoding="utf-8")
    script = Path(__file__).resolve().parents[1] / "scripts" / "apply_routing_metadata.py"
    command = [
        sys.executable, str(script), str(target), str(reference),
        "--backup", str(backup), "--file-write-policy", str(policy),
    ]
    first = subprocess.run(command, check=True, capture_output=True, text=True)
    assert json.loads(first.stdout)["models"] == ["auto-dynamic", "auto-strong"]
    assert backup.read_bytes() == original_bytes
    migrated = yaml.safe_load(target.read_text(encoding="utf-8"))
    assert migrated["models"][0] == {**original["models"][0], "file_write_allowed": False}
    assert migrated["models"][1] == {**original["models"][1], "file_write_allowed": True}
    assert migrated["aliases"] == original["aliases"]

    content = target.read_bytes()
    second = subprocess.run(command, check=True, capture_output=True, text=True)
    assert json.loads(second.stdout)["status"] == "unchanged"
    assert target.read_bytes() == content
    assert backup.read_bytes() == original_bytes
