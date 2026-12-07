from __future__ import annotations

import json

import httpx
import pytest

from conftest import API_KEY, AUTH, response_for, running_gateway


@pytest.mark.asyncio
async def test_anthropic_messages_request_and_response_are_converted() -> None:
    requests = []

    def handler(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        return response_for(request, content="CLAUDE_ALFA_OK")

    payload = {
        "model": "cloud-general",
        "system": [{"type": "text", "text": "Be concise"}],
        "messages": [
            {"role": "user", "content": [{"type": "text", "text": "Reply exactly"}]},
            {"role": "system", "content": [{"type": "text", "text": "Restricted mode"}]},
        ],
        "max_tokens": 32,
        "temperature": 0,
    }
    async with running_gateway(handler) as client:
        response = await client.post("/v1/messages", json=payload, headers=AUTH)
    assert response.status_code == 200
    assert response.headers["X-AI-Gateway-Model"] == "cloud-general"
    upstream = json.loads(requests[0].content)
    assert upstream["messages"] == [
        {"role": "system", "content": "Be concise\n\nRestricted mode"},
        {"role": "user", "content": "Reply exactly"},
    ]
    assert upstream["max_tokens"] == 32
    assert "system" not in upstream
    data = response.json()
    assert data["type"] == "message"
    assert data["role"] == "assistant"
    assert data["content"] == [{"type": "text", "text": "CLAUDE_ALFA_OK"}]
    assert data["stop_reason"] == "end_turn"


@pytest.mark.asyncio
async def test_anthropic_tools_and_tool_results_keep_identifiers() -> None:
    requests = []

    def handler(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        return httpx.Response(200, json={
            "id": "chatcmpl-tools",
            "created": 1,
            "model": "cloud-upstream",
            "choices": [{
                "index": 0,
                "message": {
                    "role": "assistant",
                    "content": None,
                    "tool_calls": [{
                        "id": "call_123", "type": "function",
                        "function": {"name": "lookup", "arguments": '{"city":"Moscow"}'},
                    }],
                },
                "finish_reason": "tool_calls",
            }],
            "usage": {"prompt_tokens": 10, "completion_tokens": 4, "total_tokens": 14},
        })

    payload = {
        "model": "cloud-general",
        "messages": [
            {"role": "assistant", "content": [{
                "type": "tool_use", "id": "call_previous", "name": "lookup", "input": {},
            }]},
            {"role": "user", "content": [
                {"type": "tool_result", "tool_use_id": "call_previous", "content": "done"},
                {"type": "text", "text": "Continue"},
            ]},
        ],
        "max_tokens": 64,
        "tools": [
            {"name": "lookup", "description": "Look up a value", "input_schema": {"type": "object"}},
            {"name": "Write", "description": "Write a file", "input_schema": {"type": "object"}},
        ],
        "tool_choice": {"type": "tool", "name": "lookup"},
    }
    async with running_gateway(handler) as client:
        response = await client.post("/v1/messages", json=payload, headers=AUTH)
    assert response.status_code == 200
    upstream = json.loads(requests[0].content)
    assert upstream["messages"][0]["tool_calls"][0]["id"] == "call_previous"
    assert upstream["messages"][1] == {"role": "tool", "tool_call_id": "call_previous", "content": "done"}
    assert upstream["messages"][2] == {"role": "user", "content": "Continue"}
    assert upstream["tools"][0]["function"]["parameters"] == {"type": "object"}
    assert upstream["tool_choice"] == "required"
    assert [tool["function"]["name"] for tool in upstream["tools"]] == ["lookup"]
    data = response.json()
    assert data["content"] == [{
        "type": "tool_use", "id": "call_123", "name": "lookup", "input": {"city": "Moscow"},
    }]
    assert data["stop_reason"] == "tool_use"
    assert data["usage"]["input_tokens"] == 10
    assert data["usage"]["output_tokens"] == 4


@pytest.mark.asyncio
async def test_anthropic_stream_has_complete_sse_lifecycle() -> None:
    async with running_gateway(lambda request: response_for(request, content="CLAUDE_STREAM_OK")) as client:
        response = await client.post(
            "/v1/messages",
            json={"model": "cloud-general", "messages": [{"role": "user", "content": "Hello"}],
                  "max_tokens": 32, "stream": True},
            headers=AUTH,
        )
    assert response.status_code == 200
    assert response.headers["content-type"].startswith("text/event-stream")
    events = []
    for block in response.text.strip().split("\n\n"):
        event_type = next(line[7:] for line in block.splitlines() if line.startswith("event: "))
        data = json.loads(next(line[6:] for line in block.splitlines() if line.startswith("data: ")))
        events.append((event_type, data))
    assert [name for name, _ in events] == [
        "message_start",
        "content_block_start",
        "content_block_delta",
        "content_block_stop",
        "message_delta",
        "message_stop",
    ]
    assert events[2][1]["delta"] == {"type": "text_delta", "text": "CLAUDE_STREAM_OK"}
    assert events[-2][1]["delta"]["stop_reason"] == "end_turn"


@pytest.mark.asyncio
async def test_anthropic_accepts_x_api_key_and_keeps_personal_data_gate() -> None:
    async with running_gateway(lambda request: response_for(request)) as client:
        accepted = await client.post(
            "/v1/messages",
            json={"model": "cloud-general", "messages": [{"role": "user", "content": "Hello"}], "max_tokens": 32},
            headers={"X-API-Key": API_KEY},
        )
        rejected = await client.post(
            "/v1/messages",
            json={"model": "cloud-general", "messages": [{"role": "user", "content": "Hello"}],
                  "max_tokens": 32, "data_classification": "personal"},
            headers=AUTH,
        )
    assert accepted.status_code == 200
    assert rejected.status_code == 403


@pytest.mark.asyncio
async def test_anthropic_stream_upstream_failure_is_not_a_success_event() -> None:
    async with running_gateway(lambda request: httpx.Response(503)) as client:
        response = await client.post(
            "/v1/messages",
            json={"model": "cloud-general", "messages": [{"role": "user", "content": "Hello"}],
                  "max_tokens": 32, "stream": True},
            headers=AUTH,
        )
    assert response.status_code == 503
    assert "data:" not in response.text
    assert response.json()["error"]["code"] == "upstream_unavailable"
