"""Seeded OpenAI-compatible chat calls with a frozen request contract."""

from __future__ import annotations

import json
import urllib.error
import urllib.request
from typing import Any


def chat_completion(
    *,
    base_url: str,
    model: str,
    messages: list[dict[str, str]],
    seed: int = 42,
    max_tokens: int = 16384,
    timeout: float = 700,
) -> tuple[str, dict[str, Any], dict[str, Any]]:
    url = base_url.rstrip("/")
    if not url.endswith("/chat/completions"):
        url += "/chat/completions"
    payload = {
        "model": model,
        "messages": messages,
        "temperature": 0.0,
        "top_p": 1.0,
        "max_tokens": max_tokens,
        "seed": seed,
        "chat_template_kwargs": {"enable_thinking": False},
    }
    request = urllib.request.Request(
        url,
        data=json.dumps(payload, ensure_ascii=False).encode("utf-8"),
        headers={"Content-Type": "application/json", "Authorization": "Bearer EMPTY"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            raw = response.read().decode("utf-8")
    except urllib.error.HTTPError as error:
        body = error.read().decode("utf-8", errors="replace")
        raise RuntimeError(f"chat API HTTP {error.code}: {body[:4000]}") from error
    data = json.loads(raw)
    choices = data.get("choices") or []
    if not choices:
        raise RuntimeError(f"chat API returned no choices: {data}")
    content = choices[0].get("message", {}).get("content") or ""
    if not content.strip():
        raise RuntimeError("chat API returned an empty response")
    return content, data.get("usage") or {}, payload
