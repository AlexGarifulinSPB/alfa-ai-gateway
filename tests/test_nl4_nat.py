from __future__ import annotations

from pathlib import Path
import shutil
import subprocess

import pytest


ROOT = Path(__file__).resolve().parents[1]
NAT = ROOT / "deploy" / "app-node-nl4-nat.sh"
DEPLOY = ROOT / "scripts" / "deploy_nl4_nat.sh"


def test_nat_preserves_existing_services_and_scopes_gateway_to_workstation() -> None:
    text = NAT.read_text(encoding="utf-8")
    assert "for p in 8080 8090" in text
    assert "-s 127.0.0.1" in text
    assert "-s 127.0.0.1" in text
    assert "--dport 18081" in text
    assert "--comment alfa-ai-gateway" in text
    assert "--to-destination 127.0.0.1" in text
    assert text.count("iptables -t nat -C PREROUTING") == 2


@pytest.mark.skipif(shutil.which("bash") is None, reason="bash is required")
def test_nat_and_deploy_scripts_have_valid_shell_syntax() -> None:
    for script in (NAT, DEPLOY):
        subprocess.run([str(shutil.which("bash")), "-n", str(script)], check=True)
