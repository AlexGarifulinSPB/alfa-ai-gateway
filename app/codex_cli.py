from __future__ import annotations

import asyncio
import json
import os
import re
import shlex
from dataclasses import dataclass
from typing import Any


class CodexCliError(Exception):
    pass


@dataclass(frozen=True)
class CodexModel:
    id: str
    alias: str
    label: str
    context_tokens: int | None = None


class CodexCli:
    """Uses the existing Codex login with isolated, non-persistent exec turns."""

    def __init__(self, command: str = "codex") -> None:
        configured = os.environ.get("AI_GATEWAY_CODEX_CLI_COMMAND", command)
        self.command = shlex.split(configured)
        if not self.command:
            raise CodexCliError("Codex CLI command is empty")

    async def _execute(
        self,
        args: list[str],
        *,
        input_text: str | None = None,
        timeout: float,
    ) -> bytes:
        try:
            process = await asyncio.create_subprocess_exec(
                *self.command,
                *args,
                stdin=asyncio.subprocess.PIPE,
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.PIPE,
            )
        except OSError as exc:
            raise CodexCliError("Codex CLI cannot be started") from exc
        try:
            stdout, _ = await asyncio.wait_for(
                process.communicate(input_text.encode("utf-8") if input_text is not None else b""),
                timeout=timeout,
            )
        except TimeoutError as exc:
            process.kill()
            await process.wait()
            raise CodexCliError("Codex CLI timed out") from exc
        if process.returncode != 0:
            raise CodexCliError("Codex CLI returned a non-zero exit status")
        return stdout

    async def list_models(self) -> list[CodexModel]:
        stdout = await self._execute(["debug", "models"], timeout=20)
        try:
            data = json.loads(stdout)
        except (UnicodeDecodeError, ValueError) as exc:
            raise CodexCliError("Codex CLI returned an invalid model catalog") from exc
        items = data.get("models") if isinstance(data, dict) else None
        if not isinstance(items, list):
            raise CodexCliError("Codex CLI model catalog has no models array")
        models = []
        for item in items:
            if not isinstance(item, dict) or item.get("supported_in_api") is not True:
                continue
            slug = item.get("slug")
            if (
                not isinstance(slug, str)
                or not re.fullmatch(r"[a-z0-9][a-z0-9.-]{0,79}", slug)
                or slug.startswith("codex-")
                or item.get("deprecated") is True
            ):
                continue
            context = item.get("context_window")
            models.append(CodexModel(
                id=slug,
                alias=slug,
                label=item.get("display_name", slug),
                context_tokens=context if isinstance(context, int) and context > 0 else None,
            ))
        if not models:
            raise CodexCliError("Codex CLI returned no supported models")
        return models

    async def run(
        self,
        *,
        input_text: str,
        model: str,
        timeout: float = 180,
    ) -> dict[str, Any]:
        args = [
            "-a", "never",
            "exec",
            "--ephemeral",
            "--ignore-user-config",
            "--ignore-rules",
            "--skip-git-repo-check",
            "--sandbox", "read-only",
            "-C", os.environ.get("AI_GATEWAY_CODEX_WORKDIR", "/tmp"),
            "-m", model,
            "--json",
            "-",
        ]
        stdout = await self._execute(args, input_text=input_text, timeout=timeout)
        result: str | None = None
        usage: dict[str, Any] = {}
        thread_id = "chatcmpl-codex-cli"
        try:
            events = [json.loads(line) for line in stdout.decode("utf-8").splitlines() if line.strip()]
        except (UnicodeDecodeError, ValueError) as exc:
            raise CodexCliError("Codex CLI returned invalid JSONL") from exc
        for event in events:
            if not isinstance(event, dict):
                continue
            if event.get("type") == "thread.started" and isinstance(event.get("thread_id"), str):
                thread_id = event["thread_id"]
            item = event.get("item")
            if (
                event.get("type") == "item.completed"
                and isinstance(item, dict)
                and item.get("type") == "agent_message"
                and isinstance(item.get("text"), str)
            ):
                result = item["text"]
            if isinstance(event.get("usage"), dict):
                usage = event["usage"]
        if result is None:
            raise CodexCliError("Codex CLI returned no agent message")
        return {"result": result, "usage": usage, "thread_id": thread_id}
