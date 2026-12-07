from __future__ import annotations

import os
from pathlib import Path
import subprocess
from unittest.mock import patch

import pytest

from scripts.install_workspace_firewall import install, rollback


def completed(*args, **kwargs) -> subprocess.CompletedProcess[str]:
    return subprocess.CompletedProcess(args=args, returncode=0)


def test_install_preserves_original_and_activates_exact_source(tmp_path: Path) -> None:
    target = tmp_path / "workspace-firewall"
    source = tmp_path / "managed-firewall"
    backup_root = tmp_path / "backups"
    target.write_text("original\n", encoding="utf-8")
    source.write_text("managed\n", encoding="utf-8")
    with patch("scripts.install_workspace_firewall.subprocess.run", side_effect=completed) as run:
        backup = install(source, target, backup_root)
    assert target.read_text(encoding="utf-8") == "managed\n"
    assert backup.read_text(encoding="utf-8") == "original\n"
    assert run.call_count == 2
    if os.name != "nt":
        assert target.stat().st_mode & 0o777 == 0o755
        assert backup.stat().st_mode & 0o777 == 0o600


def test_failed_activation_restores_original_before_raising(tmp_path: Path) -> None:
    target = tmp_path / "workspace-firewall"
    source = tmp_path / "managed-firewall"
    target.write_text("original\n", encoding="utf-8")
    source.write_text("managed\n", encoding="utf-8")
    activations = 0

    def fail_first_activation(command, **kwargs):
        nonlocal activations
        if command[0] == str(target):
            activations += 1
            if activations == 1:
                raise subprocess.CalledProcessError(1, command)
        return completed(command, **kwargs)

    with patch("scripts.install_workspace_firewall.subprocess.run", side_effect=fail_first_activation):
        with pytest.raises(subprocess.CalledProcessError):
            install(source, target, tmp_path / "backups")
    assert target.read_text(encoding="utf-8") == "original\n"
    assert activations == 2


def test_rollback_restores_selected_backup(tmp_path: Path) -> None:
    target = tmp_path / "workspace-firewall"
    backup = tmp_path / "previous-firewall"
    target.write_text("managed\n", encoding="utf-8")
    backup.write_text("original\n", encoding="utf-8")
    with patch("scripts.install_workspace_firewall.subprocess.run", side_effect=completed):
        rollback(backup, target)
    assert target.read_text(encoding="utf-8") == "original\n"
