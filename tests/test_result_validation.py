from __future__ import annotations

import hashlib
import os
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
VALIDATOR = ROOT / "adapters" / "claude-code" / "verify_result.py"
LAUNCHER = ROOT / "adapters" / "claude-code" / "claude-alfa"


def run_validator(path: Path, expected: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, str(VALIDATOR), str(path), expected],
        capture_output=True,
        text=True,
        check=False,
    )


def test_result_validator_accepts_exact_sha256(tmp_path: Path) -> None:
    target = tmp_path / "result.txt"
    content = b"expected-content\n"
    target.write_bytes(content)
    result = run_validator(target, hashlib.sha256(content).hexdigest())
    assert result.returncode == 0
    assert result.stdout == ""
    assert result.stderr == ""


def test_result_validator_rejects_mismatch_without_disclosing_content(tmp_path: Path) -> None:
    target = tmp_path / "result.txt"
    target.write_text("actual-secret-content", encoding="utf-8")
    result = run_validator(target, "0" * 64)
    assert result.returncode == 3
    assert "does not match" in result.stderr
    assert "actual-secret-content" not in result.stdout
    assert "actual-secret-content" not in result.stderr
    assert str(target) not in result.stderr


def test_result_validator_rejects_missing_file(tmp_path: Path) -> None:
    result = run_validator(tmp_path / "missing.txt", "0" * 64)
    assert result.returncode == 3
    assert "could not be read" in result.stderr


def test_result_validator_rejects_invalid_hash(tmp_path: Path) -> None:
    target = tmp_path / "result.txt"
    target.write_bytes(b"content")
    result = run_validator(target, "not-a-sha256")
    assert result.returncode == 3
    assert "64 hexadecimal" in result.stderr


def run_fake_claude(
    tmp_path: Path,
    actual: bytes,
    expected: bytes,
    original: bytes | None = None,
) -> subprocess.CompletedProcess[str]:
    target = tmp_path / "result.txt"
    if original is not None:
        target.write_bytes(original)
        target.chmod(0o640)
    fake = tmp_path / "fake-claude"
    fake.write_text('#!/usr/bin/env bash\nprintf "%s" "$ALFA_FAKE_CONTENT" > "$ALFA_FAKE_TARGET"\n', encoding="utf-8")
    fake.chmod(0o700)
    config = tmp_path / "config"
    config.mkdir()
    (config / "verify_result.py").write_bytes(VALIDATOR.read_bytes())
    temporary = tmp_path / "tmp"
    temporary.mkdir()
    env = os.environ.copy()
    env.update({
        "ALFA_GATEWAY_KEY": "test-not-a-secret",
        "ALFA_FAKE_CONTENT": actual.decode("utf-8"),
        "ALFA_FAKE_TARGET": str(target),
        "ALFA_EXPECT_FILE": str(target),
        "ALFA_EXPECT_SHA256": hashlib.sha256(expected).hexdigest(),
        "CLAUDE_ALFA_HOME": str(tmp_path / "config"),
        "CLAUDE_BIN": str(fake),
        "TMPDIR": str(temporary),
    })
    return subprocess.run(["bash", str(LAUNCHER)], env=env, capture_output=True, text=True, check=False)


def test_claude_alfa_returns_zero_when_external_result_matches(tmp_path: Path) -> None:
    result = run_fake_claude(tmp_path, b"expected-content", b"expected-content")
    assert result.returncode == 0
    assert result.stderr == ""
    assert (tmp_path / "result.txt").read_bytes() == b"expected-content"
    assert list((tmp_path / "tmp").iterdir()) == []


def test_claude_alfa_returns_three_and_removes_new_invalid_file(tmp_path: Path) -> None:
    result = run_fake_claude(tmp_path, b"actual-secret-content", b"expected-content")
    assert result.returncode == 3
    assert "does not match" in result.stderr
    assert "original file state restored" in result.stderr
    assert not (tmp_path / "result.txt").exists()
    assert "actual-secret-content" not in result.stdout
    assert "actual-secret-content" not in result.stderr
    assert list((tmp_path / "tmp").iterdir()) == []


def test_claude_alfa_restores_original_bytes_and_mode_on_mismatch(tmp_path: Path) -> None:
    result = run_fake_claude(
        tmp_path,
        b"actual-secret-content",
        b"expected-content",
        original=b"original-secret-content",
    )
    target = tmp_path / "result.txt"
    assert result.returncode == 3
    assert target.read_bytes() == b"original-secret-content"
    assert target.stat().st_mode & 0o777 == 0o640
    assert "original-secret-content" not in result.stdout
    assert "original-secret-content" not in result.stderr
    assert "actual-secret-content" not in result.stdout
    assert "actual-secret-content" not in result.stderr
