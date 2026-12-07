import hashlib
import json
from pathlib import Path
import subprocess
import sys

import pytest

from scripts.antigravity_native_patch import (
    PATCHES,
    PatchCompatibilityError,
    patch_bytes,
)


def synthetic_binary():
    size = max(offset + len(original) for offset, original, _ in PATCHES.values()) + 7
    result = bytearray(b" " * size)
    result[:6] = b"header"
    result[-7:] = b"trailer"
    for offset, original, _ in PATCHES.values():
        result[offset:offset + len(original)] = original
    return bytes(result)


def test_patches_only_the_four_verified_custom_model_gates():
    original = synthetic_binary()
    patched, statuses = patch_bytes(original)
    assert len(patched) == len(original)
    assert patched[:6] == original[:6]
    assert patched[-7:] == original[-7:]
    assert set(statuses.values()) == {"patched"}
    for offset, old, new in PATCHES.values():
        assert patched[offset:offset + len(old)] == new


def test_patch_is_idempotent():
    patched, _ = patch_bytes(synthetic_binary())
    repeated, statuses = patch_bytes(patched)
    assert repeated == patched
    assert set(statuses.values()) == {"already_patched"}


@pytest.mark.parametrize("position", range(4))
def test_unexpected_signature_is_rejected(position):
    original = bytearray(synthetic_binary())
    offset, _, _ = list(PATCHES.values())[position]
    original[offset] ^= 1
    with pytest.raises(PatchCompatibilityError):
        patch_bytes(bytes(original))


def test_unrelated_existing_replacement_does_not_block_patch():
    original = bytearray(synthetic_binary())
    _, _, replacement = next(iter(PATCHES.values()))
    original[100:100 + len(replacement)] = replacement
    patched, statuses = patch_bytes(bytes(original))
    assert set(statuses.values()) == {"patched"}
    assert patched[100:100 + len(replacement)] == replacement


def test_command_rejects_wrong_source_without_touching_target(tmp_path):
    source = tmp_path / "source.exe"
    target = tmp_path / "target.exe"
    source.write_bytes(synthetic_binary())
    target.write_bytes(b"preserve me")
    script = Path(__file__).parents[1] / "scripts" / "antigravity_native_patch.py"
    result = subprocess.run(
        [sys.executable, str(script), "--source", str(source), "--target", str(target),
         "--expected-sha256", hashlib.sha256(b"different").hexdigest()],
        capture_output=True, text=True,
    )
    assert result.returncode != 0
    assert target.read_bytes() == b"preserve me"


def test_command_writes_exact_verified_copy(tmp_path):
    source = tmp_path / "source.exe"
    target = tmp_path / "target.exe"
    original = synthetic_binary()
    source.write_bytes(original)
    script = Path(__file__).parents[1] / "scripts" / "antigravity_native_patch.py"
    result = subprocess.run(
        [sys.executable, str(script), "--source", str(source), "--target", str(target),
         "--expected-sha256", hashlib.sha256(original).hexdigest()],
        capture_output=True, text=True, check=True,
    )
    report = json.loads(result.stdout)
    assert hashlib.sha256(target.read_bytes()).hexdigest() == report["target_sha256"]
    assert source.read_bytes() == original
    target.write_bytes(original)
    assert target.read_bytes() == source.read_bytes()
