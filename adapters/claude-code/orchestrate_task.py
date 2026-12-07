#!/usr/bin/env python3
from __future__ import annotations

import fcntl
import hashlib
import json
import os
from pathlib import Path
import re
import signal
import stat
import subprocess
import sys
import tempfile
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any
import urllib.error
import urllib.parse
import urllib.request

_MAX_SPEC_BYTES = 1_048_576
_MAX_ROUTING_RESPONSE_BYTES = 65_536
_MODEL = re.compile(r"[A-Za-z0-9._-]{1,200}")
_DEFAULT_TOOLS = ("Read", "Write", "Edit", "MultiEdit", "NotebookEdit")
_ALLOWED_TOOLS = frozenset(_DEFAULT_TOOLS)


class TaskError(Exception):
    pass


class TaskBusy(Exception):
    pass


class RoutingError(Exception):
    pass


@dataclass(frozen=True)
class FileTask:
    path: str
    content: str


@dataclass(frozen=True)
class Task:
    prompt: str
    workdir: Path
    files: tuple[FileTask, ...]
    model: str | None
    route: str | None
    timeout_seconds: int
    tools: tuple[str, ...]


@dataclass(frozen=True)
class ModelSelection:
    route: str
    model: str
    score: float | None
    tier: str

    def report(self) -> dict[str, Any]:
        return {
            "route": self.route,
            "model": self.model,
            "score": self.score,
            "tier": self.tier,
        }


def _normalized_absolute(value: Any) -> bool:
    return (
        isinstance(value, str)
        and bool(value)
        and Path(value).is_absolute()
        and os.path.normpath(value) == value
        and os.path.realpath(value) == value
    )


def load_task(specification_path: str) -> Task:
    source = Path(specification_path)
    try:
        if (
            not source.is_absolute()
            or source.is_symlink()
            or not source.is_file()
            or source.stat().st_size > _MAX_SPEC_BYTES
        ):
            raise TaskError
        document = json.loads(source.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError) as exc:
        raise TaskError from exc
    if not isinstance(document, dict) or set(document) - {
        "prompt", "workdir", "files", "model", "route", "timeout_seconds", "tools",
    }:
        raise TaskError

    workdir_value = document.get("workdir")
    if not _normalized_absolute(workdir_value):
        raise TaskError
    workdir = Path(workdir_value)
    if workdir.is_symlink() or not workdir.is_dir():
        raise TaskError

    prompt = document.get("prompt", "Create or update the required files.")
    if not isinstance(prompt, str) or not prompt.strip():
        raise TaskError
    try:
        prompt.encode("utf-8")
    except UnicodeEncodeError as exc:
        raise TaskError from exc

    model = document.get("model")
    route = document.get("route")
    if model is not None and route is not None:
        raise TaskError
    if model is not None and (not isinstance(model, str) or not _MODEL.fullmatch(model)):
        raise TaskError
    if model is None:
        route = "local-write" if route is None else route
        if not isinstance(route, str) or not _MODEL.fullmatch(route):
            raise TaskError
    else:
        route = None
    timeout_seconds = document.get("timeout_seconds", 180)
    if (
        isinstance(timeout_seconds, bool)
        or not isinstance(timeout_seconds, int)
        or not 1 <= timeout_seconds <= 3600
    ):
        raise TaskError

    tools_value = document.get("tools", list(_DEFAULT_TOOLS))
    if (
        not isinstance(tools_value, list)
        or not tools_value
        or len(tools_value) > len(_ALLOWED_TOOLS)
        or any(not isinstance(tool, str) or tool not in _ALLOWED_TOOLS for tool in tools_value)
        or len(set(tools_value)) != len(tools_value)
    ):
        raise TaskError

    files_value = document.get("files")
    if not isinstance(files_value, list) or not 1 <= len(files_value) <= 128:
        raise TaskError
    files: list[FileTask] = []
    seen: set[str] = set()
    for item in files_value:
        if not isinstance(item, dict) or set(item) != {"path", "content"}:
            raise TaskError
        path = item["path"]
        content = item["content"]
        if not _normalized_absolute(path) or not isinstance(content, str) or path in seen:
            raise TaskError
        target = Path(path)
        if target == workdir or not target.is_relative_to(workdir):
            raise TaskError
        try:
            content.encode("utf-8")
        except UnicodeEncodeError as exc:
            raise TaskError from exc
        seen.add(path)
        files.append(FileTask(path=path, content=content))
    return Task(
        prompt=prompt,
        workdir=workdir,
        files=tuple(files),
        model=model,
        route=route,
        timeout_seconds=timeout_seconds,
        tools=tuple(tools_value),
    )


def build_prompt(task: Task) -> str:
    contract = json.dumps(
        {"files": [{"path": item.path, "content": item.content} for item in task.files]},
        ensure_ascii=False,
        separators=(",", ":"),
    )
    return (
        f"{task.prompt}\n\n"
        "The required final UTF-8 file contents are specified by this JSON contract. "
        "Decode JSON string escapes exactly, including final newlines. "
        "Create or update every listed file and do not create or modify any other files. "
        "After the file operations, reply exactly: CLAUDE_TASK_DONE\n"
        f"{contract}"
    )


def _gateway_key() -> str:
    configured = os.environ.get("ALFA_GATEWAY_KEY")
    if configured:
        return configured
    environment_file = Path(
        os.environ.get(
            "AI_GATEWAY_ENV_FILE",
            str(Path.home() / "alfa-ai-gateway" / "shared" / "gateway.env"),
        ),
    )
    try:
        for line in environment_file.read_text(encoding="utf-8").splitlines():
            if not line.startswith("AI_GATEWAY_API_KEYS="):
                continue
            keys = json.loads(line.split("=", 1)[1])
            if isinstance(keys, dict):
                for key in keys:
                    if isinstance(key, str) and key:
                        return key
    except (OSError, UnicodeError, json.JSONDecodeError) as exc:
        raise RoutingError from exc
    raise RoutingError


def _routing_url() -> str:
    base = os.environ.get("ALFA_GATEWAY_BASE_URL", "http://127.0.0.1:18081")
    parsed = urllib.parse.urlsplit(base)
    if (
        parsed.scheme not in {"http", "https"}
        or not parsed.hostname
        or parsed.username is not None
        or parsed.password is not None
        or parsed.path not in {"", "/"}
        or parsed.query
        or parsed.fragment
    ):
        raise RoutingError
    return base.rstrip("/") + "/v1/routing/evaluate"


def select_model(task: Task) -> ModelSelection:
    if task.route is None:
        raise RoutingError
    payload = json.dumps({
        "prompt": build_prompt(task),
        "model": task.route,
        "operation": "chat",
        "file_write": True,
        "max_output_tokens": 1024,
    }, ensure_ascii=False).encode("utf-8")
    request = urllib.request.Request(
        _routing_url(),
        data=payload,
        headers={
            "Authorization": f"Bearer {_gateway_key()}",
            "Content-Type": "application/json",
            "Accept": "application/json",
        },
        method="POST",
    )
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    try:
        with opener.open(request, timeout=min(15, task.timeout_seconds)) as response:
            encoded = response.read(_MAX_ROUTING_RESPONSE_BYTES + 1)
    except (urllib.error.URLError, TimeoutError, OSError) as exc:
        raise RoutingError from exc
    if len(encoded) > _MAX_ROUTING_RESPONSE_BYTES:
        raise RoutingError
    try:
        document = json.loads(encoded.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise RoutingError from exc
    if not isinstance(document, dict):
        raise RoutingError
    selected = document.get("selected_model")
    mode = document.get("mode")
    task_info = document.get("task")
    candidates = document.get("candidates")
    if (
        not isinstance(selected, str)
        or not _MODEL.fullmatch(selected)
        or document.get("requested_model") != task.route
        or mode not in {"explicit", "alias", "auto"}
        or not isinstance(task_info, dict)
        or task_info.get("tier") not in {"tier1_local", "tier2_junior", "tier3_middle", "tier4_senior"}
        or not isinstance(candidates, list)
    ):
        raise RoutingError
    selected_candidate = next(
        (item for item in candidates if isinstance(item, dict) and item.get("model_id") == selected),
        None,
    )
    if selected_candidate is None:
        raise RoutingError
    score = selected_candidate.get("score")
    if mode == "explicit":
        if score is not None:
            raise RoutingError
        normalized_score = None
    else:
        if isinstance(score, bool) or not isinstance(score, (int, float)) or not 0 <= score <= 100:
            raise RoutingError
        normalized_score = float(score)
    return ModelSelection(
        route=task.route,
        model=selected,
        score=normalized_score,
        tier=task_info["tier"],
    )


def _lock_workdir(workdir: Path) -> int:
    try:
        descriptor = os.open(workdir, os.O_RDONLY)
    except OSError as exc:
        raise TaskError from exc
    try:
        fcntl.flock(descriptor, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError as exc:
        os.close(descriptor)
        raise TaskBusy from exc
    except OSError as exc:
        os.close(descriptor)
        raise TaskError from exc
    return descriptor


def _emit(document: dict[str, Any], exit_code: int) -> int:
    print(json.dumps(document, separators=(",", ":")))
    return exit_code


def _failure_reason(exit_code: int) -> str:
    if exit_code == 2:
        return "adapter_rejected"
    if exit_code == 3:
        return "guard_rejected"
    if exit_code == 4:
        return "rollback_failed"
    return "claude_failed"


def _result(
    document: dict[str, Any],
    exit_code: int,
    selection: ModelSelection | None,
) -> int:
    if selection is not None:
        document["selection"] = selection.report()
    return _emit(document, exit_code)


def _journal_path() -> Path:
    return Path(os.environ.get(
        "ALFA_TASK_RESULTS_FILE",
        str(Path.home() / "alfa-ai-gateway" / "shared" / "task-results.jsonl"),
    )).expanduser()


def _record_result(
    task: Task,
    selection: ModelSelection | None,
    document: dict[str, Any],
    exit_code: int,
    started: float,
) -> bool:
    selected_model = task.model if task.model is not None else selection.model
    record = {
        "schema_version": 1,
        "recorded_at": datetime.now(timezone.utc).isoformat().replace("+00:00", "Z"),
        "model": selected_model,
        "outcome": "pass" if exit_code == 0 else "fail",
        "reason": document.get("reason", "accepted"),
        "exit_code": exit_code,
        "duration_ms": round(max(0.0, time.monotonic() - started) * 1000, 2),
        "files": len(task.files),
        "route": selection.route if selection is not None else None,
        "score": selection.score if selection is not None else None,
        "tier": selection.tier if selection is not None else None,
    }
    path = _journal_path()
    if (
        not path.is_absolute()
        or os.path.normpath(path) != str(path)
        or os.path.realpath(path.parent) != str(path.parent)
        or path.is_symlink()
        or not path.parent.is_dir()
    ):
        return False
    flags = os.O_WRONLY | os.O_CREAT | os.O_APPEND
    if hasattr(os, "O_NOFOLLOW"):
        flags |= os.O_NOFOLLOW
    try:
        descriptor = os.open(path, flags, 0o600)
        with os.fdopen(descriptor, "a", encoding="utf-8") as stream:
            if not stat.S_ISREG(os.fstat(stream.fileno()).st_mode):
                raise OSError
            os.fchmod(stream.fileno(), 0o600)
            fcntl.flock(stream.fileno(), fcntl.LOCK_EX)
            stream.write(json.dumps(record, separators=(",", ":")) + "\n")
            stream.flush()
            os.fsync(stream.fileno())
    except (OSError, TypeError, ValueError):
        return False
    return True


def _complete(
    document: dict[str, Any],
    exit_code: int,
    selection: ModelSelection | None,
    task: Task,
    started: float,
) -> int:
    if not _record_result(task, selection, document, exit_code, started):
        document["journal_recorded"] = False
    return _result(document, exit_code, selection)


def run_task(task: Task) -> int:
    descriptor = _lock_workdir(task.workdir)
    try:
        selection = None
        if task.model is None:
            try:
                selection = select_model(task)
            except RoutingError:
                return _emit({"status": "rejected", "exit_code": 6, "reason": "routing_failed"}, 6)
        selected_model = task.model if task.model is not None else selection.model
        with tempfile.TemporaryDirectory(prefix="alfa-task-") as temporary:
            manifest = Path(temporary) / "manifest.json"
            manifest.write_text(json.dumps({
                "files": [
                    {
                        "path": item.path,
                        "sha256": hashlib.sha256(item.content.encode("utf-8")).hexdigest(),
                    }
                    for item in task.files
                ],
            }), encoding="utf-8")
            launcher = Path(
                os.environ.get(
                    "CLAUDE_ALFA_BIN",
                    str(Path.home() / "alfa-ai-gateway" / "bin" / "claude-alfa"),
                ),
            ).expanduser()
            command = [
                str(launcher),
                "--restricted",
                "--strict-mcp-config",
                "--tools", ",".join(task.tools),
                "--permission-mode", "acceptEdits",
                "--no-session-persistence",
                "--output-format", "json",
                "-p", build_prompt(task),
            ]
            environment = os.environ.copy()
            environment.pop("ALFA_EXPECT_FILE", None)
            environment.pop("ALFA_EXPECT_SHA256", None)
            environment["ALFA_EXPECT_MANIFEST"] = str(manifest)
            environment["ALFA_CLAUDE_MODEL"] = selected_model
            started = time.monotonic()
            try:
                process = subprocess.Popen(
                    command,
                    stdin=subprocess.DEVNULL,
                    stdout=subprocess.PIPE,
                    stderr=subprocess.PIPE,
                    env=environment,
                    cwd=task.workdir,
                    start_new_session=True,
                )
            except OSError:
                return _result(
                    {"status": "rejected", "exit_code": 2, "reason": "adapter_unavailable"},
                    2,
                    selection,
                )
            try:
                stdout, _ = process.communicate(timeout=task.timeout_seconds)
            except subprocess.TimeoutExpired:
                try:
                    os.killpg(process.pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
                process.communicate()
                return _complete(
                    {"status": "rejected", "exit_code": 124, "reason": "timeout"},
                    124,
                    selection,
                    task,
                    started,
                )
            if process.returncode != 0:
                exit_code = process.returncode
                return _complete(
                    {
                        "status": "rejected",
                        "exit_code": exit_code,
                        "reason": _failure_reason(exit_code),
                    },
                    exit_code,
                    selection,
                    task,
                    started,
                )
            try:
                response = json.loads(stdout.decode("utf-8"))
            except (UnicodeDecodeError, json.JSONDecodeError):
                response = None
            if (
                not isinstance(response, dict)
                or response.get("is_error") is not False
                or not isinstance(response.get("result"), str)
            ):
                return _complete(
                    {"status": "rejected", "exit_code": 5, "reason": "invalid_claude_response"},
                    5,
                    selection,
                    task,
                    started,
                )
            return _complete(
                {"status": "accepted", "exit_code": 0, "files": len(task.files)},
                0,
                selection,
                task,
                started,
            )
    finally:
        os.close(descriptor)


def main() -> int:
    if len(sys.argv) != 2:
        return _emit({"status": "rejected", "exit_code": 2, "reason": "invalid_task"}, 2)
    try:
        task = load_task(sys.argv[1])
        return run_task(task)
    except TaskBusy:
        return _emit({"status": "rejected", "exit_code": 2, "reason": "task_busy"}, 2)
    except (TaskError, OSError):
        return _emit({"status": "rejected", "exit_code": 2, "reason": "invalid_task"}, 2)


if __name__ == "__main__":
    raise SystemExit(main())
