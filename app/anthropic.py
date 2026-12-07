from __future__ import annotations

import copy
import json
import time
from typing import Any, Iterator

from .errors import GatewayError


def _invalid(message: str) -> GatewayError:
    return GatewayError(400, "invalid_anthropic_request", message)


def _text_content(content: Any) -> str:
    if isinstance(content, str):
        return content
    if not isinstance(content, list):
        raise _invalid("Message content must be text or an array of content blocks")
    parts: list[str] = []
    for block in content:
        if not isinstance(block, dict):
            raise _invalid("Each Anthropic content block must be an object")
        if block.get("type") != "text" or not isinstance(block.get("text"), str):
            raise _invalid("Only text blocks are supported in this content position")
        parts.append(block["text"])
    return "".join(parts)


def _tool_result_content(content: Any) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return _text_content(content)
    if content is None:
        return ""
    raise _invalid("A tool_result requires text content")


def _assistant_tool_call(block: dict[str, Any]) -> dict[str, Any]:
    call_id = block.get("id")
    name = block.get("name")
    arguments = block.get("input")
    if not isinstance(call_id, str) or not call_id or not isinstance(name, str) or not name:
        raise _invalid("A tool_use block requires id and name")
    if not isinstance(arguments, dict):
        raise _invalid("A tool_use input must be an object")
    return {
        "id": call_id,
        "type": "function",
        "function": {"name": name, "arguments": json.dumps(arguments, ensure_ascii=False)},
    }


def _messages(value: Any) -> list[dict[str, Any]]:
    if not isinstance(value, list) or not value:
        raise GatewayError(422, "messages_required", "A non-empty messages array is required")
    converted: list[dict[str, Any]] = []
    for message in value:
        if not isinstance(message, dict) or message.get("role") not in {"user", "assistant", "system"}:
            raise _invalid("Anthropic messages must have user, assistant or system roles")
        role = message["role"]
        content = message.get("content")
        if isinstance(content, str):
            converted.append({"role": role, "content": content})
            continue
        if not isinstance(content, list):
            raise _invalid("Message content must be text or an array of content blocks")
        text_parts: list[str] = []
        tool_calls: list[dict[str, Any]] = []
        tool_results: list[dict[str, Any]] = []
        for block in content:
            if not isinstance(block, dict):
                raise _invalid("Each Anthropic content block must be an object")
            block_type = block.get("type")
            if block_type == "text" and isinstance(block.get("text"), str):
                text_parts.append(block["text"])
            elif block_type == "tool_use" and role == "assistant":
                tool_calls.append(_assistant_tool_call(block))
            elif block_type == "tool_result" and role == "user":
                call_id = block.get("tool_use_id")
                if not isinstance(call_id, str) or not call_id:
                    raise _invalid("A tool_result requires tool_use_id")
                tool_results.append({
                    "role": "tool",
                    "tool_call_id": call_id,
                    "content": _tool_result_content(block.get("content")),
                })
            else:
                raise _invalid(f"Unsupported Anthropic content block: {block_type}")
        if role == "system":
            converted.append({"role": "system", "content": "".join(text_parts)})
        elif role == "assistant":
            assistant: dict[str, Any] = {"role": "assistant", "content": "".join(text_parts) or None}
            if tool_calls:
                assistant["tool_calls"] = tool_calls
            converted.append(assistant)
        else:
            converted.extend(tool_results)
            if text_parts or not tool_results:
                converted.append({"role": "user", "content": "".join(text_parts)})
    return converted


def _tools(value: Any) -> list[dict[str, Any]]:
    if not isinstance(value, list):
        raise _invalid("The tools field must be an array")
    converted = []
    for tool in value:
        if not isinstance(tool, dict) or not isinstance(tool.get("name"), str) or not tool["name"]:
            raise _invalid("Each Anthropic tool requires a name")
        schema = tool.get("input_schema")
        if not isinstance(schema, dict):
            raise _invalid("Each Anthropic tool requires an input_schema object")
        function: dict[str, Any] = {"name": tool["name"], "parameters": schema}
        if "description" in tool:
            function["description"] = tool["description"]
        converted.append({"type": "function", "function": function})
    return converted


def _tool_choice(value: Any) -> Any:
    if not isinstance(value, dict):
        raise _invalid("The tool_choice field must be an object")
    choice_type = value.get("type")
    if choice_type in {"auto", "none"}:
        return choice_type
    if choice_type == "any":
        return "required"
    if choice_type == "tool" and isinstance(value.get("name"), str) and value["name"]:
        return {"type": "function", "function": {"name": value["name"]}}
    raise _invalid("The tool_choice type must be auto, any, none or tool")


def anthropic_request(payload: dict[str, Any]) -> dict[str, Any]:
    """Translate the Anthropic Messages subset used by Claude Code into Chat Completions."""
    messages = _messages(payload.get("messages"))
    if "system" in payload:
        system = _text_content(payload["system"])
        if system:
            messages.insert(0, {"role": "system", "content": system})
    system_content = "\n\n".join(
        message["content"] for message in messages
        if message["role"] == "system" and message["content"]
    )
    messages = [message for message in messages if message["role"] != "system"]
    if system_content:
        messages.insert(0, {"role": "system", "content": system_content})
    converted: dict[str, Any] = {"model": payload.get("model"), "messages": messages}
    max_tokens = payload.get("max_tokens")
    if isinstance(max_tokens, bool) or not isinstance(max_tokens, int) or max_tokens < 1:
        raise _invalid("The max_tokens field must be a positive integer")
    converted["max_tokens"] = max_tokens
    for option in ("temperature", "top_p", "parallel_tool_calls"):
        if option in payload:
            converted[option] = payload[option]
    if "stop_sequences" in payload:
        converted["stop"] = payload["stop_sequences"]
    if "tools" in payload:
        converted["tools"] = _tools(payload["tools"])
    if "tool_choice" in payload:
        choice = payload["tool_choice"]
        converted["tool_choice"] = _tool_choice(choice)
        if isinstance(choice, dict) and choice.get("type") == "tool":
            selected_name = choice["name"]
            selected_tools = [
                tool for tool in converted.get("tools", [])
                if tool["function"]["name"] == selected_name
            ]
            if not selected_tools:
                raise _invalid("The selected tool_choice must reference a declared tool")
            converted["tools"] = selected_tools
            converted["tool_choice"] = "required"
    return converted


def anthropic_response(data: dict[str, Any]) -> dict[str, Any]:
    choices = data.get("choices") if isinstance(data.get("choices"), list) else []
    choice = next((item for item in choices if isinstance(item, dict)), {})
    message = choice.get("message") if isinstance(choice.get("message"), dict) else {}
    response_id = str(data.get("id", "msg_gateway"))
    if response_id.startswith("chatcmpl-"):
        response_id = f"msg_{response_id.removeprefix('chatcmpl-')}"
    elif not response_id.startswith("msg_"):
        response_id = f"msg_{response_id}"
    content: list[dict[str, Any]] = []
    text = message.get("content")
    if isinstance(text, list):
        text = "".join(
            part.get("text", "") for part in text
            if isinstance(part, dict) and isinstance(part.get("text"), str)
        )
    if text is not None and not isinstance(text, str):
        text = str(text)
    if text:
        content.append({"type": "text", "text": text})
    tool_calls = message.get("tool_calls") if isinstance(message.get("tool_calls"), list) else []
    for index, call in enumerate(tool_calls):
        if not isinstance(call, dict):
            continue
        function = call.get("function") if isinstance(call.get("function"), dict) else {}
        name = function.get("name")
        if not isinstance(name, str):
            continue
        arguments = function.get("arguments", {})
        if isinstance(arguments, str):
            try:
                arguments = json.loads(arguments)
            except json.JSONDecodeError:
                arguments = {}
        if not isinstance(arguments, dict):
            arguments = {}
        content.append({
            "type": "tool_use",
            "id": call.get("id", f"call_{index}"),
            "name": name,
            "input": arguments,
        })
    finish_reason = choice.get("finish_reason")
    stop_reason = {
        "length": "max_tokens",
        "tool_calls": "tool_use",
        "stop": "end_turn",
    }.get(finish_reason, "end_turn")
    usage = data.get("usage") if isinstance(data.get("usage"), dict) else {}
    return {
        "id": response_id,
        "type": "message",
        "role": "assistant",
        "model": data.get("model"),
        "content": content,
        "stop_reason": stop_reason,
        "stop_sequence": None,
        "usage": {
            "input_tokens": usage.get("prompt_tokens", 0),
            "output_tokens": usage.get("completion_tokens", 0),
        },
    }


def anthropic_stream(data: dict[str, Any]) -> Iterator[str]:
    """Synthesize the Anthropic Messages SSE lifecycle from a completed Chat response."""
    response = anthropic_response(data)

    def event(event_type: str, **fields: Any) -> str:
        body = {"type": event_type, **fields}
        return f"event: {event_type}\ndata: {json.dumps(body, ensure_ascii=False)}\n\n"

    started = copy.deepcopy(response)
    started.update({
        "content": [],
        "stop_reason": None,
        "usage": {"input_tokens": response["usage"]["input_tokens"], "output_tokens": 0},
    })
    yield event("message_start", message=started)
    for index, block in enumerate(response["content"]):
        if block["type"] == "text":
            initial = {"type": "text", "text": ""}
            delta = {"type": "text_delta", "text": block["text"]}
        else:
            initial = {**block, "input": {}}
            delta = {
                "type": "input_json_delta",
                "partial_json": json.dumps(block["input"], ensure_ascii=False),
            }
        yield event("content_block_start", index=index, content_block=initial)
        yield event("content_block_delta", index=index, delta=delta)
        yield event("content_block_stop", index=index)
    yield event(
        "message_delta",
        delta={"stop_reason": response["stop_reason"], "stop_sequence": None},
        usage={"output_tokens": response["usage"]["output_tokens"]},
    )
    yield event("message_stop")
