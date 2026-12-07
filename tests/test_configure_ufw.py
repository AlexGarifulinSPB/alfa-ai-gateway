from __future__ import annotations

import os
from pathlib import Path
import shutil
import subprocess

import pytest


BASH = shutil.which("bash")
SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "configure_ufw.sh"
pytestmark = pytest.mark.skipif(BASH is None, reason="bash is required")


def run_ufw_script(tmp_path: Path, *args: str, sources: str = "127.0.0.1/8,100.64.0.0/10") -> subprocess.CompletedProcess[str]:
    fake_bin = tmp_path / "bin"
    fake_bin.mkdir(exist_ok=True)
    fake_ufw = fake_bin / "ufw"
    fake_ufw.write_text("#!/usr/bin/env bash\nprintf '%s\\n' \"$*\" >> \"$UFW_LOG\"\n", encoding="utf-8")
    fake_ufw.chmod(0o755)
    env = os.environ.copy()
    env["PATH"] = f"{fake_bin}{os.pathsep}{env['PATH']}"
    env["UFW_LOG"] = str(tmp_path / "ufw.log")
    env["AI_GATEWAY_UFW_SOURCES"] = sources
    return subprocess.run(
        [str(BASH), str(SCRIPT), *args],
        check=False,
        capture_output=True,
        text=True,
        env=env,
    )


def logged_rules(tmp_path: Path) -> list[str]:
    return (tmp_path / "ufw.log").read_text(encoding="utf-8").splitlines()


def test_apply_allows_only_selected_internal_sources(tmp_path: Path) -> None:
    result = run_ufw_script(tmp_path, "apply")
    assert result.returncode == 0, result.stderr
    assert logged_rules(tmp_path) == [
        "allow from 127.0.0.1/8 to any port 18081 proto tcp comment Alfa AI Gateway",
        "allow from 100.64.0.0/10 to any port 18081 proto tcp comment Alfa AI Gateway",
        "status verbose",
    ]


def test_rollback_removes_only_gateway_rules(tmp_path: Path) -> None:
    result = run_ufw_script(tmp_path, "rollback", "18081")
    assert result.returncode == 0, result.stderr
    assert logged_rules(tmp_path) == [
        "--force delete allow from 127.0.0.1/8 to any port 18081 proto tcp comment Alfa AI Gateway",
        "--force delete allow from 100.64.0.0/10 to any port 18081 proto tcp comment Alfa AI Gateway",
        "status verbose",
    ]


@pytest.mark.parametrize("port", ["0", "65536", "not-a-port"])
def test_invalid_port_is_rejected_before_firewall_changes(tmp_path: Path, port: str) -> None:
    result = run_ufw_script(tmp_path, "apply", port)
    assert result.returncode != 0
    assert not (tmp_path / "ufw.log").exists()


def test_invalid_source_is_rejected_before_any_rule_is_added(tmp_path: Path) -> None:
    result = run_ufw_script(tmp_path, "apply", sources="127.0.0.1/8,not-a-network")
    assert result.returncode != 0
    assert not (tmp_path / "ufw.log").exists()
