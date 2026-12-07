from __future__ import annotations

from pathlib import Path
from unittest.mock import Mock

import pytest

from app.ssh_tunnel import build_ssh_command, run_tunnel
from scripts.install_workstation_tunnel import TASK_NAME, install_workstation_tunnel


def test_local_tunnel_is_loopback_only_and_uses_dedicated_identity() -> None:
    command = build_ssh_command(
        "local",
        "demo-tunnel@203.0.113.10",
        endpoint="127.0.0.1:1234:127.0.0.1:1234",
        identity="/home/workspace/.ssh/alfa_lm_studio_tunnel",
        config="/dev/null",
    )
    assert command[1:3] == ["-F", "/dev/null"]
    assert command[3:7] == ["-N", "-T", "-L", "127.0.0.1:1234:127.0.0.1:1234"]
    assert "ExitOnForwardFailure=yes" in command
    assert "StrictHostKeyChecking=yes" in command
    assert command[-1] == "demo-tunnel@203.0.113.10"
    assert "0.0.0.0" not in command


def test_reverse_tunnel_has_no_shell_or_identity_argument() -> None:
    command = build_ssh_command(
        "reverse",
        "deploy@127.0.0.1",
        endpoint="127.0.0.1:1234:127.0.0.1:1234",
    )
    assert command[3] == "-R"
    assert "-i" not in command
    assert command[-1] == "deploy@127.0.0.1"


def test_tunnel_forwards_two_explicit_loopback_endpoints() -> None:
    command = build_ssh_command(
        "local",
        "demo-tunnel@203.0.113.10",
        endpoint=[
            "127.0.0.1:1234:127.0.0.1:1234",
            "127.0.0.1:1235:127.0.0.1:1235",
        ],
    )
    assert command[1:7] == [
        "-N", "-T",
        "-L", "127.0.0.1:1234:127.0.0.1:1234",
        "-L", "127.0.0.1:1235:127.0.0.1:1235",
    ]


def test_tunnel_supervisor_retries_after_network_exit(monkeypatch: pytest.MonkeyPatch) -> None:
    first = Mock()
    first.wait.return_value = 255
    second = Mock()
    second.wait.side_effect = [KeyboardInterrupt, 0]
    popen = Mock(side_effect=[first, second])
    sleep = Mock()
    monkeypatch.setattr("app.ssh_tunnel.subprocess.Popen", popen)
    monkeypatch.setattr("app.ssh_tunnel.time.sleep", sleep)
    assert run_tunnel(["ssh", "-N"], retry_delay=1) == 0
    assert popen.call_count == 2
    sleep.assert_called_once_with(1)
    second.terminate.assert_called_once_with()


def test_tunnel_rejects_malformed_destination() -> None:
    with pytest.raises(ValueError, match="single SSH destination"):
        build_ssh_command("local", "host; command", endpoint="127.0.0.1:1234:127.0.0.1:1234")


def test_workstation_installer_creates_limited_logon_task(tmp_path: Path) -> None:
    runner = Mock()
    log_file = install_workstation_tunnel(runtime_dir=tmp_path, runner=runner)
    create = runner.call_args.args[0]
    environment = runner.call_args.kwargs["env"]
    assert create[:4] == ["powershell.exe", "-NoProfile", "-NonInteractive", "-Command"]
    assert "Register-ScheduledTask" in create[-1]
    assert "Start-ScheduledTask" in create[-1]
    assert "-LogonType Interactive -RunLevel Limited" in create[-1]
    assert environment["AI_GATEWAY_TASK_NAME"] == TASK_NAME
    action = environment["AI_GATEWAY_ARGUMENTS"]
    assert "cmd.exe" not in action
    assert "ssh_tunnel.py" in action
    assert "--mode reverse --target deploy@127.0.0.1" in action
    assert "--endpoint 127.0.0.1:1234:127.0.0.1:1234" in action
    assert "--endpoint 127.0.0.1:1235:127.0.0.1:1234" in action
    assert f'--log-file "{log_file}"' in action


def test_vm_service_configures_both_loopback_endpoints() -> None:
    service = (Path(__file__).resolve().parents[1] / "deploy" / "lm-studio-tunnel.service").read_text(encoding="utf-8")
    assert "--endpoint 127.0.0.1:1234:127.0.0.1:1234" in service
    assert "--endpoint 127.0.0.1:1235:127.0.0.1:1235" in service
    assert "Restart=always" in service
