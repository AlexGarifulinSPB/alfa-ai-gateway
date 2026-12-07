from __future__ import annotations

import argparse
import json
import logging
from logging.handlers import RotatingFileHandler
from pathlib import Path
import signal
import subprocess
import time
from typing import Literal

logger = logging.getLogger("alfa_ai_gateway.ssh_tunnel")


def build_ssh_command(
    mode: Literal["local", "reverse"],
    target: str,
    *,
    endpoint: str | list[str],
    identity: str | None = None,
    config: str | None = None,
    ssh_binary: str = "ssh",
) -> list[str]:
    if mode not in {"local", "reverse"}:
        raise ValueError("mode must be local or reverse")
    if not target or any(character.isspace() for character in target):
        raise ValueError("target must be a single SSH destination")
    endpoints = [endpoint] if isinstance(endpoint, str) else endpoint
    if not endpoints:
        raise ValueError("at least one endpoint is required")
    command = [ssh_binary, "-N", "-T"]
    forward = "-L" if mode == "local" else "-R"
    for item in endpoints:
        command.extend([forward, item])
    command.extend([
        "-o", "BatchMode=yes",
        "-o", "ExitOnForwardFailure=yes",
        "-o", "StrictHostKeyChecking=yes",
        "-o", "ServerAliveInterval=15",
        "-o", "ServerAliveCountMax=3",
        "-o", "ConnectTimeout=10",
    ])
    if config:
        command[1:1] = ["-F", config]
    if identity:
        command.extend(["-i", identity])
    command.append(target)
    return command


def run_tunnel(command: list[str], *, once: bool = False, retry_delay: float = 5) -> int:
    while True:
        process = subprocess.Popen(command)
        try:
            returncode = process.wait()
        except KeyboardInterrupt:
            process.terminate()
            process.wait(timeout=10)
            return 0
        logger.info(json.dumps({"event": "ssh_tunnel_exited", "returncode": returncode}))
        if once:
            return returncode
        time.sleep(retry_delay)


def main() -> int:
    parser = argparse.ArgumentParser(description="Restarting loopback-only SSH tunnels for model runtimes")
    parser.add_argument("--mode", choices=["local", "reverse"], required=True)
    parser.add_argument("--target", required=True)
    parser.add_argument("--identity")
    parser.add_argument("--config", help="alternative SSH configuration, for example /dev/null")
    parser.add_argument("--endpoint", action="append", help="forwarding endpoint; repeat for additional runtimes")
    parser.add_argument("--once", action="store_true")
    parser.add_argument("--retry-delay", type=float, default=5)
    parser.add_argument("--log-file", type=Path)
    args = parser.parse_args()
    if args.retry_delay < 1:
        parser.error("retry delay must be at least one second")
    handlers = None
    if args.log_file:
        args.log_file.parent.mkdir(parents=True, exist_ok=True)
        handlers = [RotatingFileHandler(args.log_file, maxBytes=1_000_000, backupCount=3, encoding="utf-8")]
    logging.basicConfig(level=logging.INFO, format="%(message)s", handlers=handlers)
    signal.signal(signal.SIGTERM, lambda *_: (_ for _ in ()).throw(KeyboardInterrupt()))
    try:
        command = build_ssh_command(
            args.mode,
            args.target,
            endpoint=args.endpoint or ["127.0.0.1:1234:127.0.0.1:1234"],
            identity=args.identity,
            config=args.config,
        )
        return run_tunnel(command, once=args.once, retry_delay=args.retry_delay)
    except (OSError, ValueError) as exc:
        logger.error(json.dumps({"event": "ssh_tunnel_failed", "error": str(exc)}))
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
