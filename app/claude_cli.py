from __future__ import annotations

import asyncio
import json
import os
import re
import shlex
from dataclasses import dataclass
from typing import Any


class ClaudeCliError(Exception):
    pass


@dataclass(frozen=True)
class CliModel:
    id: str
    alias: str
    label: str


class ClaudeCli:
    """Uses the existing Claude Code login without exposing tools or session state."""

    def __init__(self, command: str = "claude") -> None:
        configured = os.environ.get("AI_GATEWAY_CLAUDE_CLI_COMMAND", command)
        self.command = shlex.split(configured)
        if not self.command:
            raise ClaudeCliError("Claude CLI command is empty")

    async def run(
        self,
        prompt: str | None = None,
        *,
        input_text: str | None = None,
        model: str | None = None,
        timeout: float = 30,
    ) -> dict[str, Any]:
        args = [
            "-p",
            "--output-format", "json",
            "--safe-mode",
            "--restricted",
            "--strict-mcp-config",
            "--tools", "",
            "--permission-mode", "dontAsk",
            "--no-session-persistence",
        ]
        if model:
            args.extend(["--model", model])
        if prompt is not None:
            args.append(prompt)
        if self.command[0] == "ssh" and len(self.command) >= 3:
            # OpenSSH joins remote arguments, so quote them as one remote command.
            command = [*self.command[:2], shlex.join([*self.command[2:], *args])]
        else:
            command = [*self.command, *args]
        try:
            process = await asyncio.create_subprocess_exec(
                *command,
                stdin=asyncio.subprocess.PIPE,
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.PIPE,
            )
        except OSError as exc:
            raise ClaudeCliError("Claude CLI cannot be started") from exc
        try:
            stdout, _ = await asyncio.wait_for(
                process.communicate(input_text.encode("utf-8") if input_text is not None else b""),
                timeout=timeout,
            )
        except TimeoutError as exc:
            process.kill()
            await process.wait()
            raise ClaudeCliError("Claude CLI timed out") from exc
        if process.returncode != 0:
            raise ClaudeCliError("Claude CLI returned a non-zero exit status")
        try:
            data = json.loads(stdout)
        except (UnicodeDecodeError, ValueError) as exc:
            raise ClaudeCliError("Claude CLI returned an invalid JSON response") from exc
        if not isinstance(data, dict) or data.get("is_error") is True or not isinstance(data.get("result"), str):
            raise ClaudeCliError("Claude CLI returned an unsuccessful response")
        return data

    async def list_models(self) -> list[CliModel]:
        data = await self.run("/model", timeout=15)
        match = re.search(r"Available:\s*(.*?),\s*or a full model ID", data["result"])
        if not match:
            raise ClaudeCliError("Claude CLI did not return its model aliases")
        aliases = []
        for value in match.group(1).split(","):
            alias = value.strip().strip("`.")
            if (
                re.fullmatch(r"[a-z][a-z0-9-]*", alias)
                and alias not in {"best", "default", "opusplan"}
                and alias not in aliases
            ):
                aliases.append(alias)
        models = []
        for alias in aliases:
            selected = await self.run(f"/model {alias}", timeout=15)
            label_match = re.search(r"Set model to `([^`]+)`", selected["result"])
            if not label_match:
                raise ClaudeCliError("Claude CLI did not identify the selected model")
            label = label_match.group(1)
            normalized = re.sub(r"[^a-z0-9]+", "-", label.lower()).strip("-")
            normalized = normalized.removeprefix("claude-")
            if not normalized:
                raise ClaudeCliError("Claude CLI returned an empty model identifier")
            models.append(CliModel(id=f"claude-{normalized}", alias=alias, label=label))
        return models
