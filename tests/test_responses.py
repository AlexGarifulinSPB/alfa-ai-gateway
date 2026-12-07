from __future__ import annotations

import json

import httpx
import pytest

from conftest import AUTH, response_for, running_gateway


@pytest.mark.asyncio
async def test_responses_request_and_response_are_converted() -> None:
    requests = []

    def handler(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        return response_for(request, content="CODEX_OK")

    payload = {
        "model": "cloud-general",
        "instructions": "Be concise",
        "input": "Reply exactly",
        "max_output_tokens": 32,
        "temperature": 0,
    }
    async with running_gateway(handler) as client:
        response = await client.post("/v1/responses", json=payload, headers=AUTH)
    assert response.status_code == 200
    assert response.headers["X-AI-Gateway-Model"] == "cloud-general"
    upstream = json.loads(requests[0].content)
    assert upstream["messages"] == [
        {"role": "system", "content": "Be concise"},
        {"role": "user", "content": "Reply exactly"},
    ]
    assert upstream["max_tokens"] == 32
    assert "instructions" not in upstream
    data = response.json()
    assert data["object"] == "response"
    assert data["status"] == "completed"
    assert data["output_text"] == "CODEX_OK"
    assert data["output"][0]["content"] == [{"type": "output_text", "text": "CODEX_OK", "annotations": []}]


@pytest.mark.asyncio
async def test_responses_tools_calls_and_outputs_keep_identifiers() -> None:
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
        "input": [
            {"type": "function_call", "call_id": "call_previous", "name": "lookup", "arguments": "{}"},
            {"type": "function_call_output", "call_id": "call_previous", "output": "done"},
            {"type": "message", "role": "user", "content": [{"type": "input_text", "text": "Continue"}]},
        ],
        "tools": [
            {
                "type": "function", "name": "lookup", "description": "Look up a value",
                "parameters": {"type": "object"}, "strict": True,
            },
            {"type": "namespace", "name": "multi_agent_v1", "tools": []},
            {"type": "web_search", "external_web_access": False},
        ],
        "tool_choice": {"type": "function", "name": "lookup"},
    }
    async with running_gateway(handler) as client:
        response = await client.post("/v1/responses", json=payload, headers=AUTH)
    assert response.status_code == 200
    upstream = json.loads(requests[0].content)
    assert upstream["messages"][0]["tool_calls"][0]["id"] == "call_previous"
    assert upstream["messages"][1] == {"role": "tool", "tool_call_id": "call_previous", "content": "done"}
    assert upstream["tools"][0]["function"]["name"] == "lookup"
    assert upstream["tool_choice"]["function"]["name"] == "lookup"
    data = response.json()
    assert data["output"][0]["type"] == "function_call"
    assert data["output"][0]["call_id"] == "call_123"
    assert data["output"][0]["arguments"] == '{"city":"Moscow"}'
    assert data["usage"] == {"input_tokens": 10, "output_tokens": 4, "total_tokens": 14}


@pytest.mark.asyncio
async def test_responses_stream_has_complete_sse_lifecycle() -> None:
    async with running_gateway(lambda request: response_for(request, content="STREAM_OK")) as client:
        response = await client.post(
            "/v1/responses",
            json={"model": "cloud-general", "input": "Hello", "stream": True},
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
        "response.created",
        "response.output_item.added",
        "response.content_part.added",
        "response.output_text.delta",
        "response.output_text.done",
        "response.content_part.done",
        "response.output_item.done",
        "response.completed",
    ]
    assert [data["sequence_number"] for _, data in events] == list(range(len(events)))
    assert events[3][1]["delta"] == "STREAM_OK"
    assert events[-1][1]["response"]["output_text"] == "STREAM_OK"


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("payload", "headers", "status"),
    [
        ({"model": "cloud-general", "input": "Hello"}, {}, 401),
        ({"model": "cloud-general", "input": "Hello", "data_classification": "personal"}, AUTH, 403),
    ],
)
async def test_responses_reuses_auth_and_personal_data_policies(payload, headers, status) -> None:
    called = False

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal called
        called = True
        return response_for(request)

    async with running_gateway(handler) as client:
        response = await client.post("/v1/responses", json=payload, headers=headers)
    assert response.status_code == status
    assert called is False
