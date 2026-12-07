from __future__ import annotations

import json
from pathlib import Path
import subprocess
import sys

import yaml


def test_managed_aliases_resolve_only_enabled_approved_upstreams(tmp_path: Path) -> None:
    target = tmp_path / "models.approved.yaml"
    reference = tmp_path / "routing.aliases.yaml"
    backup = tmp_path / "backup.yaml"
    original = {
        "models": [
            {
                "id": "auto-clover",
                "enabled": True,
                "provider": "openai_compatible",
                "base_url": "http://127.0.0.1:1234/v1",
                "upstream_model": "clover-upstream",
                "capabilities": ["chat"],
                "quality_score": 100,
            },
            {
                "id": "auto-disabled",
                "enabled": False,
                "provider": "openai_compatible",
                "base_url": "http://127.0.0.1:1234/v1",
                "upstream_model": "disabled-upstream",
                "capabilities": ["chat"],
            },
        ],
        "aliases": {"existing": ["auto-clover"]},
    }
    target.write_text(yaml.safe_dump(original, sort_keys=False), encoding="utf-8")
    original_bytes = target.read_bytes()
    reference.write_text(yaml.safe_dump({"aliases": {
        "local-agent": ["clover-upstream"],
        "local-1c": ["disabled-upstream"],
        "local-vision": ["missing-upstream"],
    }}), encoding="utf-8")
    script = Path(__file__).resolve().parents[1] / "scripts" / "apply_routing_aliases.py"
    command = [
        sys.executable,
        str(script),
        str(target),
        str(reference),
        "--backup",
        str(backup),
    ]

    first = subprocess.run(command, check=True, capture_output=True, text=True)
    result = json.loads(first.stdout)
    assert result["status"] == "updated"
    assert result["changed"] == ["local-agent"]
    assert result["skipped"] == ["local-1c", "local-vision"]
    migrated = yaml.safe_load(target.read_text(encoding="utf-8"))
    assert migrated["aliases"]["local-agent"] == ["auto-clover"]
    assert migrated["aliases"]["existing"] == ["auto-clover"]
    assert "local-1c" not in migrated["aliases"]
    assert "local-vision" not in migrated["aliases"]
    assert migrated["models"] == original["models"]
    assert backup.read_bytes() == original_bytes

    content = target.read_bytes()
    second = subprocess.run(command, check=True, capture_output=True, text=True)
    assert json.loads(second.stdout)["status"] == "unchanged"
    assert target.read_bytes() == content
    assert backup.read_bytes() == original_bytes


def test_managed_aliases_reject_unknown_existing_references(tmp_path: Path) -> None:
    target = tmp_path / "models.approved.yaml"
    reference = tmp_path / "routing.aliases.yaml"
    target.write_text(yaml.safe_dump({
        "models": [],
        "aliases": {"broken": ["auto-unknown"]},
    }), encoding="utf-8")
    reference.write_text(yaml.safe_dump({"aliases": {"local-agent": ["clover"]}}), encoding="utf-8")
    script = Path(__file__).resolve().parents[1] / "scripts" / "apply_routing_aliases.py"
    result = subprocess.run([
        sys.executable,
        str(script),
        str(target),
        str(reference),
        "--backup",
        str(tmp_path / "backup.yaml"),
    ], capture_output=True, text=True)
    assert result.returncode != 0
    assert "unknown models" in result.stderr
    assert not (tmp_path / "backup.yaml").exists()
