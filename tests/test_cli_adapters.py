from __future__ import annotations

import http.client
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import importlib.util
import json
from pathlib import Path
import threading
import tomllib

import pytest

ROOT = Path(__file__).resolve().parents[1]


def test_codex_adapter_uses_responses_and_isolated_home() -> None:
    config = tomllib.loads((ROOT / "adapters/codex-cli/config.toml").read_text())
    provider = config["model_providers"]["alfa"]
    assert config["model"] == "claude-sonnet"
    assert config["model_provider"] == "alfa"
    assert provider["wire_api"] == "responses"
    assert provider["base_url"] == "http://127.0.0.1:18081/v1"
    assert provider["env_key"] == "ALFA_GATEWAY_KEY"
    assert "api_key" not in provider
    launcher = (ROOT / "adapters/codex-cli/codex-alfa").read_text()
    assert 'CODEX_HOME="${CODEX_ALFA_HOME:-$HOME/.codex-alfa-gateway}"' in launcher
    assert "AI_GATEWAY_API_KEYS=" in launcher
    installer = (ROOT / "scripts/install_codex_adapter.sh").read_text()
    assert "BASH_SOURCE[0]" in installer
    assert "git rev-parse" not in installer
    assert '$HOME/alfa-ai-gateway/bin/codex-alfa' in installer


def test_claude_adapter_uses_messages_and_isolated_home() -> None:
    launcher = (ROOT / "adapters/claude-code/claude-alfa").read_text()
    assert 'CLAUDE_CONFIG_DIR="${CLAUDE_ALFA_HOME:-$HOME/.claude-alfa-gateway}"' in launcher
    assert 'ANTHROPIC_BASE_URL="${ALFA_GATEWAY_BASE_URL:-http://127.0.0.1:18081}"' in launcher
    assert 'ANTHROPIC_MODEL="${ALFA_CLAUDE_MODEL:-claude-sonnet}"' in launcher
    assert 'CLAUDE_CODE_MAX_CONTEXT_TOKENS="${ALFA_CLAUDE_CONTEXT_TOKENS:-200000}"' in launcher
    assert "AI_GATEWAY_API_KEYS=" in launcher
    assert 'exec "${CLAUDE_BIN:-/usr/bin/claude}" --settings "$CLAUDE_CONFIG_DIR/settings.json" "$@"' in launcher
    assert 'EXPECT_FILE="${ALFA_EXPECT_FILE:-}"' in launcher
    assert 'EXPECT_SHA256="${ALFA_EXPECT_SHA256:-}"' in launcher
    assert 'EXPECT_MANIFEST="${ALFA_EXPECT_MANIFEST:-}"' in launcher
    assert 'python3 "$CLAUDE_CONFIG_DIR/verify_result.py" backup-manifest "$EXPECT_MANIFEST" "$BACKUP_DIR"' in launcher
    assert 'python3 "$CLAUDE_CONFIG_DIR/verify_result.py" verify-manifest "$EXPECT_MANIFEST" "$BACKUP_DIR"' in launcher
    assert 'python3 "$CLAUDE_CONFIG_DIR/verify_result.py" "$EXPECT_FILE" "$EXPECT_SHA256"' in launcher
    assert "sk-ant-" not in launcher
    settings = json.loads((ROOT / "adapters/claude-code/settings.json").read_text())
    assert settings["modelOverrides"]["claude-sonnet-5-5"] == "claude-sonnet"
    post_write = settings["hooks"]["PostToolUse"][0]
    assert post_write["matcher"] == "Write|Edit|MultiEdit|NotebookEdit"
    assert post_write["hooks"][0]["onFailure"] == "block"
    assert "$CLAUDE_CONFIG_DIR/verify_write.py" in post_write["hooks"][0]["command"]
    installer = (ROOT / "scripts/install_claude_adapter.sh").read_text()
    assert "BASH_SOURCE[0]" in installer
    assert 'install -m 600 "$ROOT/adapters/claude-code/settings.json" "$TARGET/settings.json"' in installer
    assert 'install -m 700 "$ROOT/adapters/claude-code/verify_write.py" "$TARGET/verify_write.py"' in installer
    assert 'install -m 700 "$ROOT/adapters/claude-code/verify_result.py" "$TARGET/verify_result.py"' in installer
    assert "git rev-parse" not in installer
    assert '$HOME/alfa-ai-gateway/bin/claude-alfa' in installer
    assert '$HOME/alfa-ai-gateway/bin/claude-alfa-task' in installer
    assert '$HOME/alfa-ai-gateway/bin/claude-alfa-task-results' in installer
    assert 'install -m 755 "$ROOT/adapters/claude-code/orchestrate_task.py" "$ORCHESTRATOR"' in installer
    assert 'install -m 755 "$ROOT/adapters/claude-code/summarize_task_results.py" "$RESULTS"' in installer


def test_kimi_adapter_uses_chat_and_contains_no_key() -> None:
    config = tomllib.loads((ROOT / "adapters/kimi-cli/config.toml").read_text())
    assert config["default_model"] == "claude-sonnet"
    assert config["providers"]["alfa"]["type"] == "openai"
    assert config["providers"]["alfa"]["api_key_env"] == "ALFA_GATEWAY_KEY"
    assert config["models"]["local-code"] == {
        "provider": "alfa",
        "model": "local-code",
        "max_context_size": 200000,
        "capabilities": ["tool_use"],
    }
    assert config["telemetry"] is False
    assert "api_key =" not in (ROOT / "adapters/kimi-cli/config.toml").read_text()


def load_kimi_runner():
    path = ROOT / "adapters/kimi-cli/run_kimi_alfa.py"
    spec = importlib.util.spec_from_file_location("run_kimi_alfa", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_kimi_runner_is_noninteractive_and_isolates_home() -> None:
    module = load_kimi_runner()
    assert module.validate_args(["-p", "Reply exactly: OK"]) == ["-p", "Reply exactly: OK", "--output-format", "text"]
    with pytest.raises(SystemExit):
        module.validate_args([])
    script = module.remote_script(["-p", "OK"], "/isolated/home", "/opt/kimi", 90)
    assert "export HOME=/isolated/home" in script
    assert "export ALFA_GATEWAY_KEY=diagnostic-not-a-secret" in script
    assert "secret-not-real" not in script
    assert "/root/.kimi-code" not in script


def test_kimi_auth_proxy_replaces_placeholder_and_preserves_stream() -> None:
    """Given a placeholder, When proxying SSE, Then only local auth reaches upstream unchanged."""
    observed = {}
    response_body = b'data: {"choices":[{"delta":{"tool_calls":[]}}]}\n\ndata: [DONE]\n\n'

    class Upstream(BaseHTTPRequestHandler):
        def do_POST(self) -> None:
            observed["authorization"] = self.headers.get("Authorization")
            observed["body"] = self.rfile.read(int(self.headers.get("Content-Length", "0")))
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.send_header("X-AI-Gateway-Model", "local-test-model")
            self.end_headers()
            self.wfile.write(response_body)

        def log_message(self, format: str, *args: object) -> None:
            pass

    upstream = ThreadingHTTPServer(("127.0.0.1", 0), Upstream)
    upstream_thread = threading.Thread(target=upstream.serve_forever, daemon=True)
    upstream_thread.start()
    module = load_kimi_runner()
    proxy = module.GatewayAuthProxy(upstream.server_address[1], 0, "real-test-key")
    connection = http.client.HTTPConnection("127.0.0.1", proxy.listen_port, timeout=10)
    try:
        connection.request(
            "POST", "/v1/chat/completions", body=b'{"stream":true}',
            headers={"Authorization": "Bearer diagnostic-not-a-secret", "Content-Type": "application/json"},
        )
        response = connection.getresponse()
        assert response.status == 200
        assert response.getheader("X-AI-Gateway-Model") == "local-test-model"
        assert response.read() == response_body
    finally:
        connection.close()
        proxy.close()
        upstream.shutdown()
        upstream.server_close()
        upstream_thread.join(timeout=5)
    assert observed == {"authorization": "Bearer real-test-key", "body": b'{"stream":true}'}
    assert proxy.server.server_address[0] == "127.0.0.1"


def test_kimi_relay_does_not_use_prohibited_vm_forwarding() -> None:
    source = (ROOT / "adapters/kimi-cli/run_kimi_alfa.py").read_text()
    compile(source, "run_kimi_alfa.py", "exec")
    assert '"exec nc 127.0.0.1 18081"' in source
    assert '"-L"' not in source
    assert "finally:" in source
    assert "remote_tunnel.terminate()" in source
    assert "proxy.close()" in source
