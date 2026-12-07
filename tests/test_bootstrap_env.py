from __future__ import annotations

import json
from pathlib import Path
import subprocess
import sys


def test_bootstrap_env_creates_private_roles_and_preserves_file(tmp_path: Path) -> None:
    target = tmp_path / "gateway.env"
    script = Path(__file__).resolve().parents[1] / "scripts" / "bootstrap_env.py"
    first = subprocess.run([sys.executable, str(script), str(target)], check=True, capture_output=True, text=True)
    content = target.read_text(encoding="utf-8")
    assert "created" in first.stdout
    assert "AI_GATEWAY_API_KEYS=" in content
    assert "token_urlsafe" not in content
    if sys.platform != "win32":
        assert target.stat().st_mode & 0o777 == 0o600
    raw_keys = next(line.split("=", 1)[1] for line in content.splitlines() if line.startswith("AI_GATEWAY_API_KEYS="))
    keys = json.loads(raw_keys)
    assert len(keys) == 2
    assert "crm" in keys.values()
    assert any(isinstance(value, dict) and value.get("role") == "admin" for value in keys.values())

    second = subprocess.run([sys.executable, str(script), str(target)], check=True, capture_output=True, text=True)
    assert "preserved" in second.stdout
    assert target.read_text(encoding="utf-8") == content
