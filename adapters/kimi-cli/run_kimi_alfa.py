#!/usr/bin/env python3
"""Run non-interactive Kimi Code CLI through Alfa AI Gateway without exposing keys to app-node."""
from __future__ import annotations

import http.client
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import os
from pathlib import Path
import shlex
import socket
import subprocess
import sys
import threading
import time


def validate_args(args: list[str]) -> list[str]:
    if not any(arg == "-p" or arg == "--prompt" or arg.startswith("--prompt=") for arg in args):
        raise SystemExit("Use non-interactive mode: run_kimi_alfa.py -p 'Your prompt'")
    if not any(arg == "--output-format" or arg.startswith("--output-format=") for arg in args):
        args = [*args, "--output-format", "text"]
    return args


def remote_script(args: list[str], home: str, binary: str, timeout: int) -> str:
    command = " ".join([shlex.quote(binary), *(shlex.quote(arg) for arg in args)])
    return (
        "export ALFA_GATEWAY_KEY=diagnostic-not-a-secret\n"
        f"export HOME={shlex.quote(home)}\n"
        "export NO_COLOR=1\n"
        f"exec timeout {timeout} {command}\n"
    )


def run(command: list[str], **kwargs) -> subprocess.CompletedProcess[str]:
    return subprocess.run(command, capture_output=True, encoding="utf-8", errors="replace", **kwargs)


def pump(source, destination, close_destination: bool = False) -> None:
    try:
        while True:
            data = source.recv(65536) if hasattr(source, "recv") else source.read(65536)
            if not data:
                break
            if hasattr(destination, "sendall"):
                destination.sendall(data)
            else:
                destination.write(data)
                destination.flush()
    except (OSError, ValueError):
        pass
    finally:
        if close_destination:
            try:
                destination.close()
            except OSError:
                pass


class GatewayAuthProxy:
    """Loopback proxy that replaces the app-node placeholder with the local gateway key."""

    def __init__(self, upstream_port: int, listen_port: int, api_key: str) -> None:
        self.upstream_port = upstream_port
        self.api_key = api_key
        proxy = self

        class Handler(BaseHTTPRequestHandler):
            def _forward(self) -> None:
                body = self.rfile.read(int(self.headers.get("Content-Length", "0")))
                headers = {
                    "Authorization": f"Bearer {proxy.api_key}",
                    "Content-Type": self.headers.get("Content-Type", "application/json"),
                    "Accept": self.headers.get("Accept", "application/json"),
                    "User-Agent": self.headers.get("User-Agent", "kimi-alfa-auth-proxy"),
                }
                connection = http.client.HTTPConnection("127.0.0.1", proxy.upstream_port, timeout=120)
                try:
                    connection.request(self.command, self.path, body=body, headers=headers)
                    response = connection.getresponse()
                    self.send_response(response.status)
                    for name in (
                        "Content-Type", "X-AI-Gateway-Model", "X-AI-Gateway-Score",
                        "X-AI-Gateway-Tier", "X-AI-Gateway-Attempts", "X-Request-ID",
                    ):
                        value = response.getheader(name)
                        if value:
                            self.send_header(name, value)
                    self.send_header("Connection", "close")
                    self.end_headers()
                    while True:
                        chunk = response.read1(65536)
                        if not chunk:
                            break
                        self.wfile.write(chunk)
                        self.wfile.flush()
                except (OSError, http.client.HTTPException):
                    try:
                        self.send_error(502)
                    except OSError:
                        pass
                finally:
                    connection.close()
                    self.close_connection = True

            do_GET = _forward
            do_POST = _forward

            def log_message(self, format: str, *args: object) -> None:
                pass

        self.server = ThreadingHTTPServer(("127.0.0.1", listen_port), Handler)
        self.server.daemon_threads = True
        self.listen_port = self.server.server_address[1]
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)
        self.thread.start()

    def close(self) -> None:
        self.server.shutdown()
        self.server.server_close()
        self.thread.join(timeout=5)


class SshRelay:
    """Bridge app-node to app-node when app-node SSH prohibits direct-tcpip."""

    def __init__(self, vm_host: str, listen_port: int) -> None:
        self.vm_host = vm_host
        self.listen_port = listen_port
        self.stop_event = threading.Event()
        self.processes: list[subprocess.Popen] = []
        self.listener = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        self.listener.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        self.listener.bind(("127.0.0.1", listen_port))
        self.listener.listen(8)
        self.listener.settimeout(0.5)
        threading.Thread(target=self._accept, daemon=True).start()

    def _accept(self) -> None:
        while not self.stop_event.is_set():
            try:
                client, _ = self.listener.accept()
            except socket.timeout:
                continue
            except OSError:
                break
            threading.Thread(target=self._handle, args=(client,), daemon=True).start()

    def _handle(self, client: socket.socket) -> None:
        process = subprocess.Popen(
            ["ssh", "-o", "BatchMode=yes", self.vm_host, "exec nc 127.0.0.1 18081"],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            bufsize=0,
        )
        self.processes.append(process)
        threading.Thread(target=pump, args=(client, process.stdin, True), daemon=True).start()
        pump(process.stdout, client)
        try:
            client.close()
        except OSError:
            pass
        if process.poll() is None:
            process.terminate()

    def close(self) -> None:
        self.stop_event.set()
        self.listener.close()
        for process in self.processes:
            if process.poll() is None:
                process.terminate()
        for process in self.processes:
            try:
                process.wait(timeout=3)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait(timeout=3)


def gateway_key(vm_host: str) -> str:
    if os.environ.get("ALFA_GATEWAY_KEY"):
        return os.environ["ALFA_GATEWAY_KEY"]
    program = """import json
from pathlib import Path
lines = Path('/home/workspace/alfa-ai-gateway/shared/gateway.env').read_text().splitlines()
value = next(line.split('=', 1)[1] for line in lines if line.startswith('AI_GATEWAY_API_KEYS='))
print(next(iter(json.loads(value))))
"""
    result = run(["ssh", "-o", "BatchMode=yes", vm_host, "python3 -"], input=program, timeout=20)
    if result.returncode != 0 or not result.stdout.strip():
        raise RuntimeError("Could not read the gateway key; set ALFA_GATEWAY_KEY explicitly")
    return result.stdout.strip()


def main(args: list[str]) -> int:
    args = validate_args(args)
    vm_host = os.environ.get("KIMI_ALFA_VM_HOST", "app-node-codex")
    kimi_host = os.environ.get("KIMI_ALFA_SSH_HOST", "deploy@127.0.0.1")
    home = os.environ.get("KIMI_ALFA_HOME", "/root/.config/kimi-code-alfa-gateway")
    binary = os.environ.get("KIMI_ALFA_BIN", "/root/.local/opt/kimi-code/2.5.2/bin/kimi")
    timeout = int(os.environ.get("KIMI_ALFA_TIMEOUT", "90"))
    relay = SshRelay(vm_host, int(os.environ.get("KIMI_ALFA_RELAY_PORT", "19081")))
    proxy = None
    remote_tunnel = None
    try:
        key = gateway_key(vm_host)
        proxy = GatewayAuthProxy(relay.listen_port, int(os.environ.get("KIMI_ALFA_PROXY_PORT", "19082")), key)
        config_dir = f"{home}/.kimi-code"
        config = Path(__file__).with_name("config.toml").read_text()
        configured = run(
            ["ssh", "-o", "BatchMode=yes", kimi_host,
             f"mkdir -p {shlex.quote(config_dir)} && chmod 700 {shlex.quote(home)} {shlex.quote(config_dir)} && cat > {shlex.quote(config_dir + '/config.toml')}"],
            input=config,
            timeout=20,
        )
        if configured.returncode != 0:
            raise RuntimeError(f"Could not configure isolated Kimi profile: {configured.stderr[-500:]}")
        remote_tunnel = subprocess.Popen(
            ["ssh", "-N", "-o", "ExitOnForwardFailure=yes", "-o", "BatchMode=yes",
             "-R", f"127.0.0.1:18081:127.0.0.1:{proxy.listen_port}", kimi_host],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        time.sleep(4)
        health = run(
            ["ssh", "-o", "BatchMode=yes", kimi_host,
             "curl --silent --show-error --fail --max-time 8 http://127.0.0.1:18081/health"],
            timeout=15,
        )
        if health.returncode != 0:
            raise RuntimeError(f"Gateway tunnel is unavailable: {health.stderr[-500:]}")
        result = run(
            ["ssh", "-o", "BatchMode=yes", kimi_host, "tr -d '\\r' | sh"],
            input=remote_script(args, home, binary, timeout),
            timeout=timeout + 20,
        )
        sys.stdout.write(result.stdout)
        sys.stderr.write(result.stderr)
        return result.returncode
    finally:
        if remote_tunnel is not None:
            remote_tunnel.terminate()
            try:
                remote_tunnel.wait(timeout=5)
            except subprocess.TimeoutExpired:
                remote_tunnel.kill()
                remote_tunnel.wait(timeout=5)
        if proxy is not None:
            proxy.close()
        relay.close()


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
