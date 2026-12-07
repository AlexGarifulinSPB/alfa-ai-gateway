#!/usr/bin/env python3
from __future__ import annotations

import hashlib
import hmac
import json
import os
from pathlib import Path
import re
import stat
import sys
import tempfile

_SHA256 = re.compile(r"[0-9a-fA-F]{64}")


def validate(file_path: str, expected_sha256: str) -> str | None:
    target = Path(file_path)
    if not target.is_absolute():
        return "ALFA_EXPECT_FILE must be an absolute path"
    if not _SHA256.fullmatch(expected_sha256):
        return "ALFA_EXPECT_SHA256 must contain exactly 64 hexadecimal characters"
    try:
        actual = hashlib.sha256(target.read_bytes()).hexdigest()
    except OSError:
        return "the expected result file could not be read"
    if not hmac.compare_digest(actual, expected_sha256.lower()):
        return "result SHA-256 does not match ALFA_EXPECT_SHA256"
    return None


def backup(file_path: str, backup_dir: str) -> str | None:
    target = Path(file_path)
    directory = Path(backup_dir)
    if not target.is_absolute() or not directory.is_absolute():
        return "result and backup paths must be absolute"
    if target.is_symlink():
        return "an existing symlink cannot be guarded"
    try:
        existed = target.exists()
        if existed and not target.is_file():
            return "an existing non-regular file cannot be guarded"
        if not directory.is_dir():
            return "backup directory is unavailable"
        mode = stat.S_IMODE(target.stat().st_mode) if existed else None
        if existed:
            with (directory / "original.bin").open("xb") as stream:
                stream.write(target.read_bytes())
        with (directory / "state.json").open("x", encoding="utf-8") as stream:
            json.dump({"existed": existed, "mode": mode}, stream)
    except OSError:
        return "the original file could not be backed up"
    return None


def restore(file_path: str, backup_dir: str) -> str | None:
    target = Path(file_path)
    directory = Path(backup_dir)
    temporary: str | None = None
    try:
        state = json.loads((directory / "state.json").read_text(encoding="utf-8"))
        if not isinstance(state, dict) or not isinstance(state.get("existed"), bool):
            return "backup state is invalid"
        if state["existed"]:
            mode = state.get("mode")
            if not isinstance(mode, int):
                return "backup mode is invalid"
            original = (directory / "original.bin").read_bytes()
            target.parent.mkdir(parents=True, exist_ok=True)
            descriptor, temporary = tempfile.mkstemp(prefix=".alfa-result-", dir=target.parent)
            with os.fdopen(descriptor, "wb") as stream:
                stream.write(original)
            os.chmod(temporary, stat.S_IMODE(mode))
            os.replace(temporary, target)
            temporary = None
        else:
            if target.is_dir() and not target.is_symlink():
                return "a created directory cannot be removed safely"
            target.unlink(missing_ok=True)
    except (OSError, json.JSONDecodeError, TypeError, ValueError):
        return "the original file state could not be restored"
    finally:
        if temporary is not None:
            try:
                Path(temporary).unlink(missing_ok=True)
            except OSError:
                pass
    return None


def load_manifest(manifest_path: str | Path) -> list[tuple[str, str]]:
    manifest = Path(manifest_path)
    if not manifest.is_absolute() or manifest.is_symlink() or not manifest.is_file():
        raise ValueError("manifest must be an absolute regular non-symlink file")
    if manifest.stat().st_size > 1_048_576:
        raise ValueError("manifest is too large")
    document = json.loads(manifest.read_text(encoding="utf-8"))
    if not isinstance(document, dict) or set(document) != {"files"}:
        raise ValueError("manifest must contain only files")
    files = document["files"]
    if not isinstance(files, list) or not files or len(files) > 128:
        raise ValueError("manifest files must contain 1 to 128 entries")
    entries: list[tuple[str, str]] = []
    seen: set[str] = set()
    for item in files:
        if not isinstance(item, dict) or set(item) != {"path", "sha256"}:
            raise ValueError("each manifest entry must contain path and sha256")
        path = item["path"]
        expected = item["sha256"]
        if (
            not isinstance(path, str)
            or not Path(path).is_absolute()
            or os.path.normpath(path) != path
            or not isinstance(expected, str)
            or not _SHA256.fullmatch(expected)
            or path in seen
        ):
            raise ValueError("manifest entries must be unique normalized paths with SHA-256")
        seen.add(path)
        entries.append((path, expected.lower()))
    return entries


def backup_manifest(manifest_path: str, backup_dir: str) -> str | None:
    entries = load_manifest(manifest_path)
    directory = Path(backup_dir)
    if not directory.is_absolute() or not directory.is_dir():
        return "backup directory is unavailable"
    try:
        for index, (path, _) in enumerate(entries):
            entry_dir = directory / str(index)
            entry_dir.mkdir()
            reason = backup(path, str(entry_dir))
            if reason is not None:
                return f"manifest entry {index} could not be backed up"
        with (directory / "manifest.json").open("x", encoding="utf-8") as stream:
            json.dump({"files": [{"path": path, "sha256": expected} for path, expected in entries]}, stream)
    except OSError:
        return "manifest backup could not be created"
    return None


def verify_manifest(backup_dir: str) -> tuple[int, str | None]:
    directory = Path(backup_dir)
    entries = load_manifest(directory / "manifest.json")
    failed = [index for index, (path, expected) in enumerate(entries) if validate(path, expected) is not None]
    if not failed:
        return 0, None
    rollback_failed: list[int] = []
    for index in reversed(range(len(entries))):
        path = entries[index][0]
        if restore(path, str(directory / str(index))) is not None:
            rollback_failed.append(index)
    if rollback_failed:
        entries_text = ",".join(str(index) for index in sorted(rollback_failed))
        return 4, f"Result rollback failed for manifest entries: {entries_text}"
    entries_text = ",".join(str(index) for index in failed)
    return 3, f"Result validation failed for manifest entries: {entries_text}; original file states restored"


def main() -> int:
    if len(sys.argv) == 4 and sys.argv[1] == "backup":
        reason = backup(sys.argv[2], sys.argv[3])
        if reason is not None:
            print(f"Result backup failed: {reason}", file=sys.stderr)
            return 2
        return 0
    if len(sys.argv) == 4 and sys.argv[1] == "backup-manifest":
        try:
            reason = backup_manifest(sys.argv[2], sys.argv[3])
        except (OSError, json.JSONDecodeError, TypeError, ValueError):
            reason = "manifest is invalid or unreadable"
        if reason is not None:
            print(f"Result backup failed: {reason}", file=sys.stderr)
            return 2
        return 0
    if len(sys.argv) == 4 and sys.argv[1] == "verify-manifest":
        try:
            status, message = verify_manifest(sys.argv[3])
        except (OSError, json.JSONDecodeError, TypeError, ValueError):
            print("Result rollback failed: saved manifest is invalid or unreadable", file=sys.stderr)
            return 4
        if message is not None:
            print(message, file=sys.stderr)
        return status
    if len(sys.argv) not in {3, 4}:
        print("Usage: verify_result.py ABSOLUTE_FILE EXPECTED_SHA256 [BACKUP_DIR]", file=sys.stderr)
        return 2
    reason = validate(sys.argv[1], sys.argv[2])
    if reason is not None:
        if len(sys.argv) == 4:
            restore_reason = restore(sys.argv[1], sys.argv[3])
            if restore_reason is not None:
                print(f"Result rollback failed: {restore_reason}", file=sys.stderr)
                return 4
            print(f"Result validation failed: {reason}; original file state restored", file=sys.stderr)
        else:
            print(f"Result validation failed: {reason}", file=sys.stderr)
        return 3
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
