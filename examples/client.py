#!/usr/bin/env python3
"""Minimal client: AI_GATEWAY_KEY is read without printing it."""

from __future__ import annotations

import json
import os
import urllib.request

base_url = os.environ.get("AI_GATEWAY_URL", "http://127.0.0.1:8080")
api_key = os.environ["AI_GATEWAY_KEY"]
payload = {
    "model": "auto",
    "messages": [{"role": "user", "content": "Кратко объясни, что умеет этот шлюз."}],
}
request = urllib.request.Request(
    f"{base_url.rstrip('/')}/v1/chat/completions",
    data=json.dumps(payload, ensure_ascii=False).encode("utf-8"),
    headers={
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json",
        "X-Data-Classification": "internal",
    },
    method="POST",
)
with urllib.request.urlopen(request, timeout=60) as response:
    print(json.dumps(json.load(response), ensure_ascii=False, indent=2))
