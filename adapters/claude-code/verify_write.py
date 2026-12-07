#!/usr/bin/env python3
from __future__ import annotations

import json
from pathlib import Path
import sys
from typing import Any


def block(reason: str) -> int:
    print(json.dumps({
        "decision": "block",
        "reason": f"Write post-validation failed: {reason}",
    }, ensure_ascii=False))
    return 0


def validate(payload: dict[str, Any]) -> str | None:
    if payload.get("hook_event_name") != "PostToolUse":
        return "unexpected hook event"
    tool_name = payload.get("tool_name")
    if tool_name == "Write":
        return validate_write(payload)
    if tool_name == "Edit":
        return validate_edit(payload)
    if tool_name == "MultiEdit":
        return validate_multi_edit(payload)
    if tool_name == "NotebookEdit":
        return validate_notebook_edit(payload)
    return "unexpected hook event"


def validate_write(payload: dict[str, Any]) -> str | None:
    tool_input = payload.get("tool_input")
    if not isinstance(tool_input, dict):
        return "tool_input is missing"
    file_path = tool_input.get("file_path")
    content = tool_input.get("content")
    if not isinstance(file_path, str) or not file_path or not isinstance(content, str):
        return "file_path and content are required"
    target = Path(file_path)
    if not target.is_absolute():
        return "file_path must be absolute"
    try:
        actual = target.read_bytes()
    except OSError:
        return "the written file could not be read"
    if actual != content.encode("utf-8"):
        return "file bytes differ from tool_input.content"
    return None


def validate_edit(payload: dict[str, Any]) -> str | None:
    tool_input = payload.get("tool_input")
    tool_response = payload.get("tool_response")
    if not isinstance(tool_input, dict) or not isinstance(tool_response, dict):
        return "tool_input and tool_response are required"
    file_path = tool_input.get("file_path")
    old_string = tool_input.get("old_string")
    new_string = tool_input.get("new_string")
    replace_all = tool_input.get("replace_all")
    if (
        not isinstance(file_path, str)
        or not file_path
        or not isinstance(old_string, str)
        or not isinstance(new_string, str)
        or not isinstance(replace_all, bool)
    ):
        return "Edit file_path, old_string, new_string and replace_all are required"
    target = Path(file_path)
    if not target.is_absolute():
        return "file_path must be absolute"
    original_file = tool_response.get("originalFile")
    if not isinstance(original_file, str):
        return "tool_response.originalFile is required"
    if (
        tool_response.get("filePath") != file_path
        or tool_response.get("oldString") != old_string
        or tool_response.get("newString") != new_string
        or tool_response.get("replaceAll") is not replace_all
    ):
        return "tool_response does not match tool_input"
    if replace_all:
        expected = original_file.replace(old_string, new_string)
    else:
        expected = original_file.replace(old_string, new_string, 1)
    try:
        actual = target.read_bytes()
    except OSError:
        return "the edited file could not be read"
    if actual != expected.encode("utf-8"):
        return "file bytes differ from the expected Edit result"
    return None


def validate_multi_edit(payload: dict[str, Any]) -> str | None:
    tool_input = payload.get("tool_input")
    tool_response = payload.get("tool_response")
    if not isinstance(tool_input, dict) or not isinstance(tool_response, dict):
        return "tool_input and tool_response are required"
    file_path = tool_input.get("file_path")
    edits = tool_input.get("edits")
    if not isinstance(file_path, str) or not file_path or not isinstance(edits, list) or not edits:
        return "MultiEdit file_path and a non-empty edits list are required"
    target = Path(file_path)
    if not target.is_absolute():
        return "file_path must be absolute"
    original_file = tool_response.get("originalFileContents")
    if not isinstance(original_file, str):
        return "tool_response.originalFileContents is required"
    response_edits = tool_response.get("edits")
    if tool_response.get("filePath") != file_path or not isinstance(response_edits, list):
        return "tool_response does not match tool_input"
    if len(response_edits) != len(edits):
        return "tool_response edits differ from tool_input"
    normalized_edits: list[tuple[str, str, bool]] = []
    for edit, response_edit in zip(edits, response_edits):
        if not isinstance(edit, dict) or not isinstance(response_edit, dict):
            return "MultiEdit edits must be objects"
        old_string = edit.get("old_string")
        new_string = edit.get("new_string")
        replace_all = edit.get("replace_all", False)
        if (
            not isinstance(old_string, str)
            or not isinstance(new_string, str)
            or not isinstance(replace_all, bool)
        ):
            return "MultiEdit old_string, new_string and replace_all have invalid types"
        if (
            response_edit.get("old_string") != old_string
            or response_edit.get("new_string") != new_string
            or response_edit.get("replace_all") is not replace_all
        ):
            return "tool_response edits differ from tool_input"
        normalized_edits.append((old_string, new_string, replace_all))
    expected = original_file
    for old_string, new_string, replace_all in normalized_edits:
        if replace_all:
            expected = expected.replace(old_string, new_string)
        else:
            expected = expected.replace(old_string, new_string, 1)
    try:
        actual = target.read_bytes()
    except OSError:
        return "the edited file could not be read"
    if actual != expected.encode("utf-8"):
        return "file bytes differ from the expected MultiEdit result"
    return None


def validate_notebook_edit(payload: dict[str, Any]) -> str | None:
    tool_input = payload.get("tool_input")
    tool_response = payload.get("tool_response")
    if not isinstance(tool_input, dict) or not isinstance(tool_response, dict):
        return "tool_input and tool_response are required"
    notebook_path = tool_input.get("notebook_path")
    cell_id = tool_input.get("cell_id")
    new_source = tool_input.get("new_source")
    edit_mode = tool_input.get("edit_mode")
    if (
        not isinstance(notebook_path, str)
        or not notebook_path
        or not isinstance(cell_id, str)
        or not cell_id
        or not isinstance(new_source, str)
        or not isinstance(edit_mode, str)
    ):
        return "NotebookEdit notebook_path, cell_id, new_source and edit_mode are required"
    if edit_mode not in {"replace", "insert", "delete"}:
        return "unsupported NotebookEdit edit_mode"
    target = Path(notebook_path)
    if not target.is_absolute():
        return "notebook_path must be absolute"
    original_text = tool_response.get("original_file")
    updated_text = tool_response.get("updated_file")
    if not isinstance(original_text, str):
        return "tool_response.original_file is required"
    if not isinstance(updated_text, str):
        return "tool_response.updated_file is required"
    try:
        expected = json.loads(original_text)
        updated = json.loads(updated_text)
    except (json.JSONDecodeError, TypeError):
        return "notebook original_file or updated_file is invalid JSON"
    if not isinstance(expected, dict) or not isinstance(updated, dict):
        return "notebook documents must be objects"
    cells = expected.get("cells")
    if not isinstance(cells, list):
        return "notebook cells must be a list"
    matching_indices = [
        index for index, cell in enumerate(cells)
        if isinstance(cell, dict) and cell.get("id") == cell_id
    ]
    if len(matching_indices) != 1:
        return "NotebookEdit cell_id must identify exactly one cell"
    cell_index = matching_indices[0]
    cell = cells[cell_index]
    source = cell.get("source")
    if isinstance(source, str):
        old_source = source
    elif isinstance(source, list) and all(isinstance(line, str) for line in source):
        old_source = "".join(source)
    else:
        return "the original notebook cell source is invalid"
    requested_cell_type = tool_input.get("cell_type")
    if requested_cell_type is not None and requested_cell_type not in {"code", "markdown", "raw"}:
        return "NotebookEdit cell_type must be code, markdown or raw"
    if edit_mode == "insert" and requested_cell_type is None:
        return "NotebookEdit insert requires cell_type"
    if edit_mode == "delete" and new_source:
        return "NotebookEdit delete requires empty new_source"
    if (
        tool_response.get("notebook_path") != notebook_path
        or tool_response.get("edit_mode") != edit_mode
        or tool_response.get("new_source") != new_source
        or tool_response.get("error") != ""
    ):
        return "tool_response does not match tool_input"
    response_cell_id = tool_response.get("cell_id")
    if edit_mode == "insert":
        existing_ids = {item.get("id") for item in cells if isinstance(item, dict)}
        if not isinstance(response_cell_id, str) or not response_cell_id or response_cell_id in existing_ids:
            return "NotebookEdit insert response_cell_id must be new"
        new_cell = {
            "cell_type": requested_cell_type,
            "id": response_cell_id,
            "source": new_source,
            "metadata": {},
        }
        if requested_cell_type == "code":
            new_cell["execution_count"] = None
            new_cell["outputs"] = []
        cells.insert(cell_index + 1, new_cell)
        expected_cell_type = requested_cell_type
    else:
        if response_cell_id != cell_id or tool_response.get("old_source") != old_source:
            return "tool_response does not match tool_input"
        expected_cell_type = cell.get("cell_type")
        if edit_mode == "replace":
            cell["source"] = new_source
            if requested_cell_type is not None:
                cell["cell_type"] = requested_cell_type
                expected_cell_type = requested_cell_type
        else:
            cells.pop(cell_index)
    if tool_response.get("cell_type") != expected_cell_type:
        return "tool_response cell_type does not match the expected notebook"
    if updated != expected:
        return "updated_file differs from the expected notebook"
    try:
        actual = target.read_bytes()
    except OSError:
        return "the edited notebook could not be read"
    if actual != updated_text.encode("utf-8"):
        return "file bytes differ from tool_response.updated_file"
    return None


def main() -> int:
    try:
        payload = json.load(sys.stdin)
        if not isinstance(payload, dict):
            return block("hook input must be an object")
        reason = validate(payload)
    except Exception:
        return block("validator input or execution error")
    if reason is not None:
        return block(reason)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
