from __future__ import annotations

import json

import httpx
import pytest

from conftest import AUTH, response_for, running_gateway


@pytest.mark.asyncio
async def test_openai_stream_emits_answer_and_done(chat_payload) -> None:
    chat_payload["stream"] = True
    async with running_gateway(lambda request: response_for(request, content="AGY_OK")) as client:
        response = await client.post("/v1/chat/completions", json=chat_payload, headers=AUTH)
    assert response.status_code == 200
    assert response.headers["content-type"].startswith("text/event-stream")
    assert response.headers["X-AI-Gateway-Model"] == "cloud-general"
    assert response.headers["X-AI-Gateway-Attempts"] == "1"
    lines = [line for line in response.text.splitlines() if line]
    assert lines[-1] == "data: [DONE]"
    chunk = json.loads(lines[0][6:])
    assert chunk["object"] == "chat.completion.chunk"
    assert chunk["model"] == "upstream-answer"
    assert chunk["choices"][0]["delta"] == {"role": "assistant", "content": "AGY_OK"}
    assert chunk["choices"][0]["finish_reason"] == "stop"


@pytest.mark.asyncio
async def test_openai_stream_preserves_tool_calls(chat_payload) -> None:
    tool_call = {
        "id": "call_write",
        "type": "function",
        "function": {"name": "Write", "arguments": '{"path":"/tmp/probe.txt","content":"ok"}'},
    }

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json={
            "id": "chatcmpl-tools",
            "created": 1,
            "model": "upstream-tools",
            "choices": [{
                "index": 0,
                "message": {"role": "assistant", "content": None, "tool_calls": [tool_call]},
                "finish_reason": "tool_calls",
            }],
        })

    chat_payload["stream"] = True
    chat_payload["tools"] = [{"type": "function", "function": {"name": "Write", "parameters": {"type": "object"}}}]
    async with running_gateway(handler) as client:
        response = await client.post("/v1/chat/completions", json=chat_payload, headers=AUTH)
    assert response.status_code == 200
    lines = [line for line in response.text.splitlines() if line]
    chunk = json.loads(lines[0][6:])
    assert chunk["choices"][0]["delta"] == {"role": "assistant", "content": None, "tool_calls": [tool_call]}
    assert chunk["choices"][0]["finish_reason"] == "tool_calls"
    assert lines[-1] == "data: [DONE]"


@pytest.mark.asyncio
async def test_stream_upstream_failure_is_not_a_success_event(chat_payload) -> None:
    chat_payload["stream"] = True
    async with running_gateway(lambda request: httpx.Response(503)) as client:
        response = await client.post("/v1/chat/completions", json=chat_payload, headers=AUTH)
    assert response.status_code == 503
    assert "data:" not in response.text
    assert response.json()["error"]["code"] == "upstream_unavailable"
