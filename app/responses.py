from __future__ import annotations

import copy
import json
import time
from typing import Any, Iterator

from .errors import GatewayError


def _invalid(message: str) -> GatewayError:
    return GatewayError(400, "invalid_responses_request", message)


def _text_content(content: Any) -> str:
    if isinstance(content, str):
        return content
    if not isinstance(content, list):
        raise _invalid("Message and tool output content must be text or an array of text parts")
    parts: list[str] = []
    for part in content:
        if not isinstance(part, dict):
            raise _invalid("Each Responses content part must be an object")
        if part.get("type") not in {"input_text", "output_text", "text"} or not isinstance(part.get("text"), str):
            raise _invalid("Only input_text and output_text content parts are supported")
        parts.append(part["text"])
    return "".join(parts)


def _function_call(item: dict[str, Any]) -> dict[str, Any]:
    call_id = item.get("call_id")
    name = item.get("name")
    arguments = item.get("arguments")
    if not all(isinstance(value, str) and value for value in (call_id, name)) or not isinstance(arguments, str):
        raise _invalid("A function_call requires call_id, name and string arguments")
    return {
        "role": "assistant",
        "content": None,
        "tool_calls": [{
            "id": call_id,
            "type": "function",
            "function": {"name": name, "arguments": arguments},
        }],
    }


def _tools(value: Any) -> list[dict[str, Any]]:
    if not isinstance(value, list):
        raise _invalid("The tools field must be an array")
    converted = []
    for tool in value:
        if not isinstance(tool, dict):
            raise _invalid("Each Responses tool must be an object")
        if tool.get("type") in {"namespace", "web_search"}:
            # Codex advertises these client-side capabilities even for read-only runs.
            # They have no Chat Completions equivalent and must not reach the upstream.
            continue
        if tool.get("type") != "function":
            raise _invalid("Only Responses function tools are supported")
        name = tool.get("name")
        if not isinstance(name, str) or not name:
            raise _invalid("Each function tool requires a name")
        function: dict[str, Any] = {"name": name}
        for option in ("description", "parameters", "strict"):
            if option in tool:
                function[option] = tool[option]
        converted.append({"type": "function", "function": function})
    return converted


def _tool_choice(value: Any) -> Any:
    if isinstance(value, str):
        return value
    if isinstance(value, dict) and value.get("type") == "function" and isinstance(value.get("name"), str):
        return {"type": "function", "function": {"name": value["name"]}}
    raise _invalid("The tool_choice field must be auto, none, required or a named function")


def responses_request(payload: dict[str, Any]) -> dict[str, Any]:
    """Translate the Responses API subset used by Codex into Chat Completions."""
    messages: list[dict[str, Any]] = []
    instructions = payload.get("instructions")
    if instructions is not None:
        if not isinstance(instructions, str):
            raise _invalid("The instructions field must be a string")
        if instructions:
            messages.append({"role": "system", "content": instructions})
    source = payload.get("input")
    if isinstance(source, str):
        messages.append({"role": "user", "content": source})
    elif isinstance(source, list):
        for item in source:
            if not isinstance(item, dict):
                raise _invalid("Each Responses input item must be an object")
            item_type = item.get("type", "message")
            if item_type == "message":
                role = item.get("role")
                if role not in {"system", "developer", "user", "assistant"}:
                    raise _invalid("A Responses message has an unsupported role")
                messages.append({
                    "role": "system" if role == "developer" else role,
                    "content": _text_content(item.get("content")),
                })
            elif item_type == "function_call":
                messages.append(_function_call(item))
            elif item_type == "function_call_output":
                call_id = item.get("call_id")
                if not isinstance(call_id, str) or not call_id:
                    raise _invalid("A function_call_output requires call_id")
                messages.append({
                    "role": "tool",
                    "tool_call_id": call_id,
                    "content": _text_content(item.get("output")),
                })
            elif item_type == "reasoning":
                continue
            else:
                raise _invalid(f"Unsupported Responses input item type: {item_type}")
    else:
        raise _invalid("The input field must be a string or an array")
    if not messages:
        raise GatewayError(422, "input_required", "At least one input message is required")

    converted: dict[str, Any] = {"model": payload.get("model"), "messages": messages}
    for option in ("temperature", "top_p", "parallel_tool_calls"):
        if option in payload:
            converted[option] = payload[option]
    if "max_output_tokens" in payload:
        converted["max_tokens"] = payload["max_output_tokens"]
    if "tools" in payload:
        converted["tools"] = _tools(payload["tools"])
    if "tool_choice" in payload:
        converted["tool_choice"] = _tool_choice(payload["tool_choice"])
    return converted


def _response_usage(usage: Any) -> dict[str, Any] | None:
    if not isinstance(usage, dict):
        return None
    input_tokens = usage.get("prompt_tokens", 0)
    output_tokens = usage.get("completion_tokens", 0)
    result: dict[str, Any] = {
        "input_tokens": input_tokens,
        "output_tokens": output_tokens,
        "total_tokens": usage.get("total_tokens", input_tokens + output_tokens),
    }
    prompt_details = usage.get("prompt_tokens_details")
    if isinstance(prompt_details, dict):
        result["input_tokens_details"] = {"cached_tokens": prompt_details.get("cached_tokens", 0)}
    completion_details = usage.get("completion_tokens_details")
    if isinstance(completion_details, dict):
        result["output_tokens_details"] = {"reasoning_tokens": completion_details.get("reasoning_tokens", 0)}
    return result


def responses_response(data: dict[str, Any]) -> dict[str, Any]:
    choices = data.get("choices") if isinstance(data.get("choices"), list) else []
    choice = next((item for item in choices if isinstance(item, dict)), {})
    message = choice.get("message") if isinstance(choice.get("message"), dict) else {}
    response_id = str(data.get("id", "chatcmpl-gateway")).replace("chatcmpl-", "resp_", 1)
    if not response_id.startswith("resp_"):
        response_id = f"resp_{response_id}"
    output: list[dict[str, Any]] = []
    content = message.get("content")
    if isinstance(content, list):
        content = "".join(
            part.get("text", "") for part in content
            if isinstance(part, dict) and isinstance(part.get("text"), str)
        )
    if content is not None and not isinstance(content, str):
        content = str(content)
    if content:
        output.append({
            "id": f"msg_{response_id[5:]}",
            "type": "message",
            "status": "completed",
            "role": "assistant",
            "content": [{"type": "output_text", "text": content, "annotations": []}],
        })
    tool_calls = message.get("tool_calls") if isinstance(message.get("tool_calls"), list) else []
    for index, call in enumerate(tool_calls):
        if not isinstance(call, dict):
            continue
        function = call.get("function") if isinstance(call.get("function"), dict) else {}
        name = function.get("name")
        arguments = function.get("arguments")
        if not isinstance(name, str):
            continue
        output.append({
            "id": f"fc_{response_id[5:]}_{index}",
            "type": "function_call",
            "status": "completed",
            "call_id": call.get("id", f"call_{index}"),
            "name": name,
            "arguments": arguments if isinstance(arguments, str) else json.dumps(arguments or {}),
        })
    finish_reason = choice.get("finish_reason")
    return {
        "id": response_id,
        "object": "response",
        "created_at": data.get("created", int(time.time())),
        "status": "incomplete" if finish_reason == "length" else "completed",
        "incomplete_details": {"reason": "max_output_tokens"} if finish_reason == "length" else None,
        "error": None,
        "model": data.get("model"),
        "output": output,
        "output_text": content or "",
        "parallel_tool_calls": True,
        "tool_choice": "auto",
        "tools": [],
        "usage": _response_usage(data.get("usage")),
    }


def responses_stream(data: dict[str, Any]) -> Iterator[str]:
    """Synthesize the Responses SSE lifecycle from a completed Chat response."""
    response = responses_response(data)
    sequence = 0

    def event(event_type: str, **fields: Any) -> str:
        nonlocal sequence
        body = {"type": event_type, "sequence_number": sequence, **fields}
        sequence += 1
        return f"event: {event_type}\ndata: {json.dumps(body, ensure_ascii=False)}\n\n"

    created = copy.deepcopy(response)
    created.update({"status": "in_progress", "output": [], "output_text": "", "usage": None})
    yield event("response.created", response=created)
    for output_index, item in enumerate(response["output"]):
        started = copy.deepcopy(item)
        started["status"] = "in_progress"
        if item["type"] == "message":
            started["content"] = []
        else:
            started["arguments"] = ""
        yield event("response.output_item.added", output_index=output_index, item=started)
        if item["type"] == "message":
            part = item["content"][0]
            yield event(
                "response.content_part.added", item_id=item["id"], output_index=output_index,
                content_index=0, part={"type": "output_text", "text": "", "annotations": []},
            )
            yield event(
                "response.output_text.delta", item_id=item["id"], output_index=output_index,
                content_index=0, delta=part["text"],
            )
            yield event(
                "response.output_text.done", item_id=item["id"], output_index=output_index,
                content_index=0, text=part["text"],
            )
            yield event(
                "response.content_part.done", item_id=item["id"], output_index=output_index,
                content_index=0, part=part,
            )
        else:
            yield event(
                "response.function_call_arguments.delta", item_id=item["id"],
                output_index=output_index, delta=item["arguments"],
            )
            yield event(
                "response.function_call_arguments.done", item_id=item["id"],
                output_index=output_index, arguments=item["arguments"],
            )
        yield event("response.output_item.done", output_index=output_index, item=item)
    yield event("response.completed", response=response)
