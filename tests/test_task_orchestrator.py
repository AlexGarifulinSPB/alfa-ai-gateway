from __future__ import annotations

"""Интеграционные Given/When/Then-сценарии оркестратора.

Given точная задача с двумя новыми файлами, When оркестратор запускает Claude,
Then он сам создаёт манифест и принимает результат только при коде 0.

Given ошибка во втором файле, When завершается внешний guard,
Then оркестратор возвращает 3, а вся группа восстановлена без утечки байтов.

Given дублирующийся путь, When задача проверяется,
Then модель не запускается и возвращается код 2.

Given правильные файлы, но повреждённый JSON от Claude, When guard вернул 0,
Then оркестратор всё равно не принимает задачу и возвращает код 5.

Given ошибка самого Claude, When процесс завершается с кодом 17,
Then оркестратор сохраняет этот код и не сообщает об успехе.
"""

import http.server
import json
import os
from pathlib import Path
import stat
import subprocess
import sys
import threading

ROOT = Path(__file__).resolve().parents[1]
ORCHESTRATOR = ROOT / "adapters" / "claude-code" / "orchestrate_task.py"
LAUNCHER = ROOT / "adapters" / "claude-code" / "claude-alfa"
VALIDATOR = ROOT / "adapters" / "claude-code" / "verify_result.py"


def task_document(workdir: Path) -> dict[str, object]:
    return {
        "prompt": "Use Write exactly once for each required file. Do not modify other files.",
        "workdir": str(workdir),
        "model": "auto-test-model",
        "timeout_seconds": 30,
        "tools": ["Write"],
        "files": [
            {"path": str(workdir / "a.txt"), "content": "task_marker: ALFA_TASK_A\n"},
            {"path": str(workdir / "b.txt"), "content": "task_marker: ALFA_TASK_B\n"},
        ],
    }


def run_orchestrator(
    tmp_path: Path,
    *,
    mode: str = "success",
    duplicate: bool = False,
    originals: bool = False,
    automatic: bool = False,
    routing_mode: str = "success",
) -> subprocess.CompletedProcess[str]:
    workdir = tmp_path / "work"
    workdir.mkdir()
    document = task_document(workdir)
    if originals:
        for name, content, mode_bits in (
            ("a.txt", "original-task-a\n", 0o640),
            ("b.txt", "original-task-b\n", 0o600),
        ):
            target = workdir / name
            target.write_text(content, encoding="utf-8")
            target.chmod(mode_bits)
    if duplicate:
        document["files"][1]["path"] = document["files"][0]["path"]  # type: ignore[index]
    if automatic:
        document.pop("model")
    spec = tmp_path / "task.json"
    spec.write_text(json.dumps(document), encoding="utf-8")

    config = tmp_path / "config"
    config.mkdir()
    (config / "verify_result.py").write_bytes(VALIDATOR.read_bytes())
    fake = tmp_path / "fake-claude.py"
    fake.write_text(
        "#!/usr/bin/env python3\n"
        "import json, os, pathlib, sys\n"
        "root = pathlib.Path(os.environ['ALFA_FAKE_ROOT'])\n"
        "document = json.loads(pathlib.Path(os.environ['ALFA_FAKE_TASK_SPEC']).read_text())\n"
        "(root / 'invocation.json').write_text(json.dumps({'args': sys.argv[1:], 'manifest': os.environ.get('ALFA_EXPECT_MANIFEST'), 'single_file': os.environ.get('ALFA_EXPECT_FILE'), 'single_hash': os.environ.get('ALFA_EXPECT_SHA256'), 'model': os.environ.get('ALFA_CLAUDE_MODEL'), 'cwd': os.getcwd()}))\n"
        "mode = os.environ.get('ALFA_FAKE_MODE', 'success')\n"
        "if mode == 'model-error':\n"
        "  print(json.dumps({'type': 'result', 'is_error': True, 'result': 'failed'}))\n"
        "  raise SystemExit(17)\n"
        "for index, item in enumerate(document['files']):\n"
        "  target = pathlib.Path(item['path'])\n"
        "  content = item['content']\n"
        "  if mode == 'wrong-b' and index == 1:\n"
        "    content += 'wrong-secret-b\\n'\n"
        "  if mode == 'make-directory' and index == 1:\n"
        "    target.mkdir()\n"
        "  else:\n"
        "    target.write_text(content, encoding='utf-8')\n"
        "if mode == 'invalid-response':\n"
        "  print('not-json')\n"
        "else:\n"
        "  print(json.dumps({'type': 'result', 'is_error': False, 'result': 'CLAUDE_TASK_DONE'}))\n",
        encoding="utf-8",
    )
    fake.chmod(0o700)
    temporary = tmp_path / "tmp"
    temporary.mkdir()
    env = os.environ.copy()
    for name in ("ALFA_EXPECT_FILE", "ALFA_EXPECT_SHA256", "ALFA_EXPECT_MANIFEST"):
        env.pop(name, None)
    env.update({
        "ALFA_GATEWAY_KEY": "test-not-a-secret",
        "ALFA_TASK_RESULTS_FILE": str(tmp_path / "results.jsonl"),
        "ALFA_FAKE_ROOT": str(tmp_path),
        "ALFA_FAKE_TASK_SPEC": str(spec),
        "ALFA_FAKE_MODE": mode,
        "CLAUDE_ALFA_BIN": str(LAUNCHER),
        "CLAUDE_ALFA_HOME": str(config),
        "CLAUDE_BIN": str(fake),
        "TMPDIR": str(temporary),
    })
    server = None
    thread = None
    if automatic:
        class RoutingHandler(http.server.BaseHTTPRequestHandler):
            def do_POST(self) -> None:
                length = int(self.headers.get("Content-Length", "0"))
                payload = json.loads(self.rfile.read(length))
                (tmp_path / "routing-request.json").write_text(json.dumps({
                    "path": self.path,
                    "authorization_ok": self.headers.get("Authorization") == "Bearer test-not-a-secret",
                    "payload": payload,
                }))
                if routing_mode == "no-eligible":
                    response = {"error": {"code": "no_eligible_model"}}
                    code = 503
                elif routing_mode == "invalid":
                    response = {"selected_model": 123}
                    code = 200
                else:
                    response = {
                        "mode": "alias",
                        "requested_model": "local-write",
                        "selected_model": "auto-selected-model",
                        "task": {"tier": "tier3_middle"},
                        "candidates": [{"model_id": "auto-selected-model", "score": 91.25}],
                        "excluded": [],
                        "calculation": {},
                    }
                    code = 200
                encoded = json.dumps(response).encode()
                self.send_response(code)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(encoded)))
                self.end_headers()
                self.wfile.write(encoded)

            def log_message(self, format: str, *args: object) -> None:
                pass

        server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), RoutingHandler)
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        env["ALFA_GATEWAY_BASE_URL"] = f"http://127.0.0.1:{server.server_port}"
    try:
        return subprocess.run(
            [sys.executable, str(ORCHESTRATOR), str(spec)],
            env=env,
            capture_output=True,
            text=True,
            check=False,
        )
    finally:
        if server is not None:
            server.shutdown()
            server.server_close()
        if thread is not None:
            thread.join(timeout=5)


def status(result: subprocess.CompletedProcess[str]) -> dict[str, object]:
    assert result.stderr == ""
    return json.loads(result.stdout)


def test_orchestrator_builds_manifest_and_accepts_only_success(tmp_path: Path) -> None:
    result = run_orchestrator(tmp_path)
    assert result.returncode == 0
    assert status(result) == {"status": "accepted", "exit_code": 0, "files": 2}
    workdir = tmp_path / "work"
    assert (workdir / "a.txt").read_bytes() == b"task_marker: ALFA_TASK_A\n"
    assert (workdir / "b.txt").read_bytes() == b"task_marker: ALFA_TASK_B\n"
    invocation = json.loads((tmp_path / "invocation.json").read_text())
    assert invocation["single_file"] is None
    assert invocation["single_hash"] is None
    assert invocation["model"] == "auto-test-model"
    assert invocation["cwd"] == str(workdir)
    assert Path(invocation["manifest"]).is_absolute()
    assert not Path(invocation["manifest"]).exists()
    prompt = invocation["args"][invocation["args"].index("-p") + 1]
    assert "task_marker: ALFA_TASK_A\\n" in prompt
    for argument in ("--restricted", "--strict-mcp-config", "--permission-mode", "acceptEdits", "--no-session-persistence", "--output-format", "json"):
        assert argument in invocation["args"]
    assert "--safe-mode" not in invocation["args"]
    assert list((tmp_path / "tmp").iterdir()) == []
    assert "task_marker" not in result.stdout
    journal_text = (tmp_path / "results.jsonl").read_text()
    journal = json.loads(journal_text)
    assert journal["schema_version"] == 1
    assert journal["model"] == "auto-test-model"
    assert journal["outcome"] == "pass"
    assert journal["reason"] == "accepted"
    assert journal["exit_code"] == 0
    assert journal["files"] == 2
    assert journal["route"] is None
    assert journal["score"] is None
    assert isinstance(journal["duration_ms"], (int, float))
    assert isinstance(journal["recorded_at"], str)
    assert "task_marker" not in journal_text
    assert str(workdir) not in journal_text


def test_orchestrator_returns_three_after_group_rollback(tmp_path: Path) -> None:
    result = run_orchestrator(tmp_path, mode="wrong-b", originals=True)
    assert result.returncode == 3
    assert status(result) == {"status": "rejected", "exit_code": 3, "reason": "guard_rejected"}
    a = tmp_path / "work" / "a.txt"
    b = tmp_path / "work" / "b.txt"
    assert a.read_bytes() == b"original-task-a\n"
    assert b.read_bytes() == b"original-task-b\n"
    assert stat.S_IMODE(a.stat().st_mode) == 0o640
    assert stat.S_IMODE(b.stat().st_mode) == 0o600
    assert "original-task" not in result.stdout
    assert "wrong-secret-b" not in result.stdout
    assert list((tmp_path / "tmp").iterdir()) == []
    journal = json.loads((tmp_path / "results.jsonl").read_text())
    assert journal["model"] == "auto-test-model"
    assert journal["outcome"] == "fail"
    assert journal["reason"] == "guard_rejected"
    assert journal["exit_code"] == 3


def test_orchestrator_rejects_duplicate_before_launching_model(tmp_path: Path) -> None:
    result = run_orchestrator(tmp_path, duplicate=True)
    assert result.returncode == 2
    assert status(result) == {"status": "rejected", "exit_code": 2, "reason": "invalid_task"}
    assert not (tmp_path / "invocation.json").exists()
    assert list((tmp_path / "work").iterdir()) == []
    assert list((tmp_path / "tmp").iterdir()) == []


def test_orchestrator_rejects_invalid_claude_response_after_guard_pass(tmp_path: Path) -> None:
    result = run_orchestrator(tmp_path, mode="invalid-response")
    assert result.returncode == 5
    assert status(result) == {"status": "rejected", "exit_code": 5, "reason": "invalid_claude_response"}
    assert (tmp_path / "work" / "a.txt").read_bytes() == b"task_marker: ALFA_TASK_A\n"
    assert (tmp_path / "work" / "b.txt").read_bytes() == b"task_marker: ALFA_TASK_B\n"
    assert list((tmp_path / "tmp").iterdir()) == []


def test_orchestrator_preserves_claude_error_status(tmp_path: Path) -> None:
    result = run_orchestrator(tmp_path, mode="model-error")
    assert result.returncode == 17
    assert status(result) == {"status": "rejected", "exit_code": 17, "reason": "claude_failed"}
    assert list((tmp_path / "work").iterdir()) == []
    assert list((tmp_path / "tmp").iterdir()) == []


def test_orchestrator_uses_scoring_when_model_is_omitted(tmp_path: Path) -> None:
    """Given no model, When scoring selects one, Then its id and score reach the result."""
    result = run_orchestrator(tmp_path, automatic=True)
    assert result.returncode == 0
    assert status(result) == {
        "status": "accepted",
        "exit_code": 0,
        "files": 2,
        "selection": {
            "route": "local-write",
            "model": "auto-selected-model",
            "score": 91.25,
            "tier": "tier3_middle",
        },
    }
    invocation = json.loads((tmp_path / "invocation.json").read_text())
    assert invocation["model"] == "auto-selected-model"
    request = json.loads((tmp_path / "routing-request.json").read_text())
    assert request["path"] == "/v1/routing/evaluate"
    assert request["authorization_ok"] is True
    assert request["payload"]["model"] == "local-write"
    assert request["payload"]["operation"] == "chat"
    assert request["payload"]["file_write"] is True
    assert request["payload"]["max_output_tokens"] == 1024
    assert "task_marker: ALFA_TASK_A\\n" in request["payload"]["prompt"]
    assert list((tmp_path / "tmp").iterdir()) == []
    journal = json.loads((tmp_path / "results.jsonl").read_text())
    assert journal["outcome"] == "pass"
    assert journal["route"] == "local-write"
    assert journal["score"] == 91.25
    assert journal["tier"] == "tier3_middle"


def test_orchestrator_rejects_when_scoring_has_no_eligible_model(tmp_path: Path) -> None:
    """Given no eligible model, When scoring fails, Then Claude is never launched."""
    result = run_orchestrator(tmp_path, automatic=True, routing_mode="no-eligible")
    assert result.returncode == 6
    assert status(result) == {"status": "rejected", "exit_code": 6, "reason": "routing_failed"}
    assert not (tmp_path / "invocation.json").exists()
    assert list((tmp_path / "work").iterdir()) == []
    assert list((tmp_path / "tmp").iterdir()) == []


def test_orchestrator_rejects_invalid_scoring_response(tmp_path: Path) -> None:
    """Given malformed scoring JSON, When selection is impossible, Then the task fails closed."""
    result = run_orchestrator(tmp_path, automatic=True, routing_mode="invalid")
    assert result.returncode == 6
    assert status(result) == {"status": "rejected", "exit_code": 6, "reason": "routing_failed"}
    assert not (tmp_path / "invocation.json").exists()
    assert list((tmp_path / "work").iterdir()) == []
    assert list((tmp_path / "tmp").iterdir()) == []
