from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import stat
import subprocess

ROOT = Path(__file__).resolve().parents[1]
VALIDATOR = ROOT / "adapters" / "claude-code" / "verify_result.py"
LAUNCHER = ROOT / "adapters" / "claude-code" / "claude-alfa"


def sha256(content: bytes) -> str:
    return hashlib.sha256(content).hexdigest()


def run_fake_manifest(
    tmp_path: Path,
    actual_a: bytes,
    actual_b: bytes,
    expected_a: bytes,
    expected_b: bytes,
    *,
    original_a: bytes | None = None,
    original_b: bytes | None = None,
    duplicate: bool = False,
    make_b_directory: bool = False,
) -> subprocess.CompletedProcess[str]:
    target_a = tmp_path / "a.txt"
    target_b = tmp_path / "b.txt"
    for target, original, mode in (
        (target_a, original_a, 0o640),
        (target_b, original_b, 0o600),
    ):
        if original is not None:
            target.write_bytes(original)
            target.chmod(mode)

    entries = [{"path": str(target_a), "sha256": sha256(expected_a)}]
    entries.append({
        "path": str(target_a if duplicate else target_b),
        "sha256": sha256(expected_b),
    })
    manifest = tmp_path / "manifest.json"
    manifest.write_text(json.dumps({"files": entries}), encoding="utf-8")

    fake = tmp_path / "fake-claude"
    fake.write_text(
        "#!/usr/bin/env bash\n"
        "set -euo pipefail\n"
        "printf '%s' \"$ALFA_FAKE_A\" > \"$ALFA_TARGET_A\"\n"
        "if [[ \"${ALFA_FAKE_MAKE_DIR:-0}\" == \"1\" ]]; then\n"
        "  mkdir -p \"$ALFA_TARGET_B\"\n"
        "  printf '%s' \"$ALFA_FAKE_B\" > \"$ALFA_TARGET_B/kept.txt\"\n"
        "else\n"
        "  printf '%s' \"$ALFA_FAKE_B\" > \"$ALFA_TARGET_B\"\n"
        "fi\n",
        encoding="utf-8",
    )
    fake.chmod(0o700)
    config = tmp_path / "config"
    config.mkdir()
    (config / "verify_result.py").write_bytes(VALIDATOR.read_bytes())
    temporary = tmp_path / "tmp"
    temporary.mkdir()
    env = os.environ.copy()
    env.pop("ALFA_EXPECT_FILE", None)
    env.pop("ALFA_EXPECT_SHA256", None)
    env.update({
        "ALFA_GATEWAY_KEY": "test-not-a-secret",
        "ALFA_FAKE_A": actual_a.decode("utf-8"),
        "ALFA_FAKE_B": actual_b.decode("utf-8"),
        "ALFA_TARGET_A": str(target_a),
        "ALFA_TARGET_B": str(target_b),
        "ALFA_EXPECT_MANIFEST": str(manifest),
        "CLAUDE_ALFA_HOME": str(config),
        "CLAUDE_BIN": str(fake),
        "TMPDIR": str(temporary),
    })
    if make_b_directory:
        env["ALFA_FAKE_MAKE_DIR"] = "1"
    return subprocess.run(["bash", str(LAUNCHER)], env=env, capture_output=True, text=True, check=False)


def test_manifest_accepts_all_matching_results_and_cleans_backups(tmp_path: Path) -> None:
    result = run_fake_manifest(
        tmp_path,
        b"new-a\n",
        b"new-b\n",
        b"new-a\n",
        b"new-b\n",
    )
    assert result.returncode == 0
    assert result.stdout == ""
    assert result.stderr == ""
    assert (tmp_path / "a.txt").read_bytes() == b"new-a\n"
    assert (tmp_path / "b.txt").read_bytes() == b"new-b\n"
    assert list((tmp_path / "tmp").iterdir()) == []


def test_manifest_mismatch_restores_entire_existing_group(tmp_path: Path) -> None:
    result = run_fake_manifest(
        tmp_path,
        b"actual-secret-a",
        b"actual-secret-b",
        b"actual-secret-a",
        b"expected-b",
        original_a=b"original-secret-a",
        original_b=b"original-secret-b",
    )
    target_a = tmp_path / "a.txt"
    target_b = tmp_path / "b.txt"
    assert result.returncode == 3
    assert target_a.read_bytes() == b"original-secret-a"
    assert target_b.read_bytes() == b"original-secret-b"
    assert stat.S_IMODE(target_a.stat().st_mode) == 0o640
    assert stat.S_IMODE(target_b.stat().st_mode) == 0o600
    assert "manifest entries: 1" in result.stderr
    assert "original file states restored" in result.stderr
    for secret in (
        "actual-secret-a",
        "actual-secret-b",
        "original-secret-a",
        "original-secret-b",
    ):
        assert secret not in result.stdout
        assert secret not in result.stderr
    assert str(target_a) not in result.stderr
    assert str(target_b) not in result.stderr
    assert list((tmp_path / "tmp").iterdir()) == []


def test_manifest_mismatch_removes_entire_new_group(tmp_path: Path) -> None:
    result = run_fake_manifest(
        tmp_path,
        b"new-a",
        b"new-b",
        b"new-a",
        b"expected-b",
    )
    assert result.returncode == 3
    assert not (tmp_path / "a.txt").exists()
    assert not (tmp_path / "b.txt").exists()
    assert list((tmp_path / "tmp").iterdir()) == []


def test_manifest_rejects_duplicate_path_before_running_model(tmp_path: Path) -> None:
    result = run_fake_manifest(
        tmp_path,
        b"new-a",
        b"new-b",
        b"new-a",
        b"new-b",
        duplicate=True,
    )
    assert result.returncode == 2
    assert "manifest is invalid or unreadable" in result.stderr
    assert not (tmp_path / "a.txt").exists()
    assert not (tmp_path / "b.txt").exists()
    assert list((tmp_path / "tmp").iterdir()) == []


def test_manifest_continues_group_rollback_after_directory_error(tmp_path: Path) -> None:
    result = run_fake_manifest(
        tmp_path,
        b"actual-secret-a",
        b"actual-secret-b",
        b"actual-secret-a",
        b"expected-b",
        original_a=b"original-secret-a",
        make_b_directory=True,
    )
    target_a = tmp_path / "a.txt"
    target_b = tmp_path / "b.txt"
    assert result.returncode == 4
    assert target_a.read_bytes() == b"original-secret-a"
    assert stat.S_IMODE(target_a.stat().st_mode) == 0o640
    assert target_b.is_dir()
    assert (target_b / "kept.txt").read_bytes() == b"actual-secret-b"
    assert "rollback failed for manifest entries: 1" in result.stderr.lower()
    assert "actual-secret-a" not in result.stdout
    assert "actual-secret-a" not in result.stderr
    assert "original-secret-a" not in result.stdout
    assert "original-secret-a" not in result.stderr
    assert list((tmp_path / "tmp").iterdir()) == []
