from __future__ import annotations

import json
from pathlib import Path
import subprocess
import sys

import yaml

ROOT = Path(__file__).resolve().parents[1]
HOOK = ROOT / "adapters" / "claude-code" / "verify_write.py"


def run_hook(payload: dict) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, str(HOOK)],
        input=json.dumps(payload),
        capture_output=True,
        text=True,
        check=False,
    )


def hook_payload(path: Path, content: str) -> dict:
    return {
        "hook_event_name": "PostToolUse",
        "tool_name": "Write",
        "tool_input": {"file_path": str(path), "content": content},
    }


def test_local_write_contains_only_models_that_passed_write_validation() -> None:
    config = yaml.safe_load((ROOT / "config" / "routing.aliases.yaml").read_text(encoding="utf-8"))
    assert config["aliases"]["local-write"] == [
        "gemma-4-31b-it-ara-heretic",
        "huihui-gemma-4-26b-a4b-it-qat-unquantized-abliterated",
        "huihui-gemma-4-12b-it-qat-unquantized-abliterated",
    ]


def test_write_hook_accepts_exact_utf8_bytes(tmp_path: Path) -> None:
    target = tmp_path / "result.txt"
    content = "verification_marker: CLAUDE_WRITE_7F3C9A\n"
    target.write_bytes(content.encode("utf-8"))
    result = run_hook(hook_payload(target, content))
    assert result.returncode == 0
    assert result.stdout == ""
    assert result.stderr == ""


def test_write_hook_blocks_content_mismatch_without_disclosing_bytes(tmp_path: Path) -> None:
    target = tmp_path / "result.txt"
    target.write_text("actual-secret-content", encoding="utf-8")
    result = run_hook(hook_payload(target, "requested-content"))
    decision = json.loads(result.stdout)
    assert result.returncode == 0
    assert decision["decision"] == "block"
    assert "differ" in decision["reason"]
    assert "actual-secret-content" not in result.stdout
    assert "actual-secret-content" not in result.stderr


def test_write_hook_blocks_missing_file(tmp_path: Path) -> None:
    target = tmp_path / "missing.txt"
    result = run_hook(hook_payload(target, "content"))
    decision = json.loads(result.stdout)
    assert decision["decision"] == "block"
    assert "could not be read" in decision["reason"]


def test_write_hook_fails_closed_on_invalid_input(tmp_path: Path) -> None:
    result = run_hook({
        "hook_event_name": "PostToolUse",
        "tool_name": "Write",
        "tool_input": {"file_path": str(tmp_path / "result.txt")},
    })
    decision = json.loads(result.stdout)
    assert decision["decision"] == "block"
    assert "content are required" in decision["reason"]


def edit_payload(path: Path, original: str, old: str, new: str, replace_all: bool = False) -> dict:
    return {
        "hook_event_name": "PostToolUse",
        "tool_name": "Edit",
        "tool_input": {
            "file_path": str(path),
            "old_string": old,
            "new_string": new,
            "replace_all": replace_all,
        },
        "tool_response": {
            "filePath": str(path),
            "oldString": old,
            "newString": new,
            "originalFile": original,
            "replaceAll": replace_all,
        },
    }


def test_edit_hook_accepts_single_replacement(tmp_path: Path) -> None:
    target = tmp_path / "result.txt"
    target.write_bytes(b"alpha\ngamma\n")
    result = run_hook(edit_payload(target, "alpha\nbeta\n", "beta", "gamma"))
    assert result.returncode == 0
    assert result.stdout == ""
    assert result.stderr == ""


def test_edit_hook_accepts_replace_all(tmp_path: Path) -> None:
    target = tmp_path / "result.txt"
    target.write_bytes(b"gamma\ngamma\n")
    result = run_hook(edit_payload(target, "beta\nbeta\n", "beta", "gamma", True))
    assert result.returncode == 0
    assert result.stdout == ""
    assert result.stderr == ""


def test_edit_hook_blocks_wrong_post_image_without_disclosing_bytes(tmp_path: Path) -> None:
    target = tmp_path / "result.txt"
    target.write_text("alpha\nactual-secret-content\n", encoding="utf-8")
    result = run_hook(edit_payload(target, "alpha\noriginal-secret-content\n", "original-secret-content", "gamma"))
    decision = json.loads(result.stdout)
    assert result.returncode == 0
    assert decision["decision"] == "block"
    assert "expected Edit result" in decision["reason"]
    assert "actual-secret-content" not in result.stdout
    assert "actual-secret-content" not in result.stderr
    assert "original-secret-content" not in result.stdout
    assert "original-secret-content" not in result.stderr


def test_edit_hook_blocks_missing_original_file(tmp_path: Path) -> None:
    target = tmp_path / "result.txt"
    target.write_bytes(b"alpha\ngamma\n")
    payload = edit_payload(target, "alpha\nbeta\n", "beta", "gamma")
    del payload["tool_response"]["originalFile"]
    result = run_hook(payload)
    decision = json.loads(result.stdout)
    assert decision["decision"] == "block"
    assert "originalFile is required" in decision["reason"]


def multi_edit_payload(path: Path, original: str, edits: list[dict]) -> dict:
    normalized = [{**edit, "replace_all": edit.get("replace_all", False)} for edit in edits]
    return {
        "hook_event_name": "PostToolUse",
        "tool_name": "MultiEdit",
        "tool_input": {"file_path": str(path), "edits": edits},
        "tool_response": {
            "filePath": str(path),
            "edits": normalized,
            "originalFileContents": original,
        },
    }


def test_multi_edit_hook_accepts_sequential_replacements(tmp_path: Path) -> None:
    target = tmp_path / "result.txt"
    target.write_bytes(b"gamma\ndelta\n")
    edits = [
        {"old_string": "beta", "new_string": "gamma"},
        {"old_string": "beta", "new_string": "delta", "replace_all": False},
    ]
    result = run_hook(multi_edit_payload(target, "beta\nbeta\n", edits))
    assert result.returncode == 0
    assert result.stdout == ""
    assert result.stderr == ""


def test_multi_edit_hook_accepts_replace_all(tmp_path: Path) -> None:
    target = tmp_path / "result.txt"
    target.write_bytes(b"gamma\ngamma\nepsilon\n")
    edits = [
        {"old_string": "beta", "new_string": "gamma", "replace_all": True},
        {"old_string": "delta", "new_string": "epsilon"},
    ]
    result = run_hook(multi_edit_payload(target, "beta\nbeta\ndelta\n", edits))
    assert result.returncode == 0
    assert result.stdout == ""
    assert result.stderr == ""


def test_multi_edit_hook_blocks_wrong_post_image_without_disclosing_bytes(tmp_path: Path) -> None:
    target = tmp_path / "result.txt"
    target.write_text("alpha\nactual-secret-content\n", encoding="utf-8")
    edits = [{"old_string": "original-secret-content", "new_string": "gamma"}]
    result = run_hook(multi_edit_payload(target, "alpha\noriginal-secret-content\n", edits))
    decision = json.loads(result.stdout)
    assert result.returncode == 0
    assert decision["decision"] == "block"
    assert "expected MultiEdit result" in decision["reason"]
    assert "actual-secret-content" not in result.stdout
    assert "actual-secret-content" not in result.stderr
    assert "original-secret-content" not in result.stdout
    assert "original-secret-content" not in result.stderr


def test_multi_edit_hook_blocks_missing_original_file_contents(tmp_path: Path) -> None:
    target = tmp_path / "result.txt"
    target.write_bytes(b"alpha\ngamma\n")
    payload = multi_edit_payload(target, "alpha\nbeta\n", [{"old_string": "beta", "new_string": "gamma"}])
    del payload["tool_response"]["originalFileContents"]
    result = run_hook(payload)
    decision = json.loads(result.stdout)
    assert decision["decision"] == "block"
    assert "originalFileContents is required" in decision["reason"]


def notebook_payload(path: Path, original: dict, updated: dict) -> dict:
    original_text = json.dumps(original, separators=(",", ":")) + "\n"
    updated_text = json.dumps(updated, indent=1)
    cell = original["cells"][0]
    old_source = "".join(cell["source"]) if isinstance(cell["source"], list) else cell["source"]
    return {
        "hook_event_name": "PostToolUse",
        "tool_name": "NotebookEdit",
        "tool_input": {
            "notebook_path": str(path),
            "cell_id": cell["id"],
            "new_source": updated["cells"][0]["source"],
            "edit_mode": "replace",
        },
        "tool_response": {
            "new_source": updated["cells"][0]["source"],
            "old_source": old_source,
            "cell_type": updated["cells"][0]["cell_type"],
            "language": "python",
            "edit_mode": "replace",
            "cell_id": cell["id"],
            "error": "",
            "notebook_path": str(path),
            "original_file": original_text,
            "updated_file": updated_text,
        },
    }


def notebook_documents() -> tuple[dict, dict]:
    original = {
        "cells": [{
            "cell_type": "code",
            "execution_count": None,
            "id": "main",
            "metadata": {},
            "outputs": [],
            "source": ["alpha\n", "beta\n"],
        }],
        "metadata": {"language_info": {"name": "python"}},
        "nbformat": 4,
        "nbformat_minor": 5,
    }
    updated = json.loads(json.dumps(original))
    updated["cells"][0]["source"] = "alpha\ngamma\n"
    return original, updated


def test_notebook_edit_hook_accepts_exact_replace(tmp_path: Path) -> None:
    original, updated = notebook_documents()
    target = tmp_path / "result.ipynb"
    payload = notebook_payload(target, original, updated)
    target.write_bytes(payload["tool_response"]["updated_file"].encode("utf-8"))
    result = run_hook(payload)
    assert result.returncode == 0
    assert result.stdout == ""
    assert result.stderr == ""


def test_notebook_edit_hook_blocks_wrong_bytes_without_disclosing_content(tmp_path: Path) -> None:
    original, updated = notebook_documents()
    target = tmp_path / "result.ipynb"
    target.write_text("actual-secret-content", encoding="utf-8")
    result = run_hook(notebook_payload(target, original, updated))
    decision = json.loads(result.stdout)
    assert result.returncode == 0
    assert decision["decision"] == "block"
    assert "updated_file" in decision["reason"]
    assert "actual-secret-content" not in result.stdout
    assert "actual-secret-content" not in result.stderr


def test_notebook_edit_hook_blocks_missing_original_file(tmp_path: Path) -> None:
    original, updated = notebook_documents()
    target = tmp_path / "result.ipynb"
    payload = notebook_payload(target, original, updated)
    target.write_bytes(payload["tool_response"]["updated_file"].encode("utf-8"))
    del payload["tool_response"]["original_file"]
    result = run_hook(payload)
    decision = json.loads(result.stdout)
    assert decision["decision"] == "block"
    assert "original_file is required" in decision["reason"]


def test_notebook_edit_hook_blocks_unexpected_semantic_change(tmp_path: Path) -> None:
    original, updated = notebook_documents()
    updated["metadata"]["unexpected"] = "actual-secret-content"
    target = tmp_path / "result.ipynb"
    payload = notebook_payload(target, original, updated)
    target.write_bytes(payload["tool_response"]["updated_file"].encode("utf-8"))
    result = run_hook(payload)
    decision = json.loads(result.stdout)
    assert decision["decision"] == "block"
    assert "expected notebook" in decision["reason"]
    assert "actual-secret-content" not in result.stdout
    assert "actual-secret-content" not in result.stderr


def notebook_mode_payload(path: Path, original: dict, updated: dict, mode: str) -> dict:
    new_source = "inserted\n" if mode == "insert" else ""
    tool_input = {
        "notebook_path": str(path),
        "cell_id": "main",
        "new_source": new_source,
        "edit_mode": mode,
    }
    tool_response = {
        "new_source": new_source,
        "cell_type": "code",
        "language": "python",
        "edit_mode": mode,
        "cell_id": "new-cell" if mode == "insert" else "main",
        "error": "",
        "notebook_path": str(path),
        "original_file": json.dumps(original, separators=(",", ":")) + "\n",
        "updated_file": json.dumps(updated, indent=1),
    }
    if mode == "insert":
        tool_input["cell_type"] = "code"
    else:
        source = original["cells"][0]["source"]
        tool_response["old_source"] = "".join(source) if isinstance(source, list) else source
    return {"hook_event_name": "PostToolUse", "tool_name": "NotebookEdit", "tool_input": tool_input, "tool_response": tool_response}


def notebook_insert_documents(before: bool = False) -> tuple[dict, dict]:
    original, _ = notebook_documents()
    updated = json.loads(json.dumps(original))
    new_cell = {
        "cell_type": "code",
        "id": "new-cell",
        "source": "inserted\n",
        "metadata": {},
        "execution_count": None,
        "outputs": [],
    }
    updated["cells"].insert(0 if before else 1, new_cell)
    return original, updated


def test_notebook_edit_hook_accepts_insert_after_target(tmp_path: Path) -> None:
    original, updated = notebook_insert_documents()
    target = tmp_path / "result.ipynb"
    payload = notebook_mode_payload(target, original, updated, "insert")
    target.write_bytes(payload["tool_response"]["updated_file"].encode("utf-8"))
    result = run_hook(payload)
    assert result.returncode == 0
    assert result.stdout == ""
    assert result.stderr == ""


def test_notebook_edit_hook_blocks_insert_at_wrong_position(tmp_path: Path) -> None:
    original, updated = notebook_insert_documents(before=True)
    target = tmp_path / "result.ipynb"
    payload = notebook_mode_payload(target, original, updated, "insert")
    target.write_bytes(payload["tool_response"]["updated_file"].encode("utf-8"))
    result = run_hook(payload)
    decision = json.loads(result.stdout)
    assert decision["decision"] == "block"
    assert "expected notebook" in decision["reason"]


def test_notebook_edit_hook_blocks_reused_insert_cell_id(tmp_path: Path) -> None:
    original, updated = notebook_insert_documents()
    payload = notebook_mode_payload(tmp_path / "result.ipynb", original, updated, "insert")
    payload["tool_response"]["cell_id"] = "main"
    result = run_hook(payload)
    decision = json.loads(result.stdout)
    assert decision["decision"] == "block"
    assert "response_cell_id must be new" in decision["reason"]


def test_notebook_edit_hook_accepts_delete_and_preserves_other_cells(tmp_path: Path) -> None:
    original, _ = notebook_documents()
    original["cells"].append({"cell_type": "markdown", "id": "keep", "metadata": {}, "source": ["keep\n"]})
    updated = json.loads(json.dumps(original))
    del updated["cells"][0]
    target = tmp_path / "result.ipynb"
    payload = notebook_mode_payload(target, original, updated, "delete")
    target.write_bytes(payload["tool_response"]["updated_file"].encode("utf-8"))
    result = run_hook(payload)
    assert result.returncode == 0
    assert result.stdout == ""
    assert result.stderr == ""


def test_notebook_edit_hook_blocks_failed_delete(tmp_path: Path) -> None:
    original, updated = notebook_documents()
    target = tmp_path / "result.ipynb"
    payload = notebook_mode_payload(target, original, updated, "delete")
    target.write_bytes(payload["tool_response"]["updated_file"].encode("utf-8"))
    result = run_hook(payload)
    decision = json.loads(result.stdout)
    assert decision["decision"] == "block"
    assert "expected notebook" in decision["reason"]


def test_notebook_edit_hook_blocks_unvalidated_edit_mode(tmp_path: Path) -> None:
    original, updated = notebook_documents()
    payload = notebook_payload(tmp_path / "result.ipynb", original, updated)
    payload["tool_input"]["edit_mode"] = "unknown"
    payload["tool_response"]["edit_mode"] = "unknown"
    result = run_hook(payload)
    decision = json.loads(result.stdout)
    assert decision["decision"] == "block"
    assert "unsupported NotebookEdit edit_mode" in decision["reason"]


def test_local_write_rejects_safe_mode_because_it_disables_hooks() -> None:
    launcher = (ROOT / "adapters" / "claude-code" / "claude-alfa").read_text(encoding="utf-8")
    assert '[[ "$ANTHROPIC_MODEL" == "local-write" ]]' in launcher
    assert '[[ "$argument" == "--safe-mode" ]]' in launcher
    assert "local-write requires Write post-validation" in launcher
