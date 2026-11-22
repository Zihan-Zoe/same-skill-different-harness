from __future__ import annotations

import json,time,uuid

from typing import Any

def to_converse(payload: dict[str, Any]) -> tuple[list, list, dict, dict]:
    """OpenAI chat payload -> (messages, system, toolConfig, audit_of_requested).

    Message order and text bytes are preserved verbatim. Tool calls and tool
    results are mapped to Converse toolUse / toolResult blocks.
    """
    system_blocks: list[dict] = []
    messages: list[dict] = []
    # OpenAI tool_call_id -> tool name, so tool results can be attributed.
    call_names: dict[str, str] = {}

    for m in payload.get("messages", []):
        role = m.get("role")
        content = m.get("content")

        if role == "system":
            if isinstance(content, str) and content:
                system_blocks.append({"text": content})
            continue

        if role == "tool":
            # Anthropic requires ALL toolResult blocks for a preceding assistant
            # turn to arrive in ONE user message ("Expected toolResult blocks at
            # messages.N.content for the following Ids: ..."). OpenAI sends one
            # `tool` message per call, so consecutive tool messages must be
            # merged into a single user turn rather than appended separately.
            tool_id = m.get("tool_call_id") or "tool_0"
            body = content if isinstance(content, str) else json.dumps(content, ensure_ascii=False)
            block = {"toolResult": {"toolUseId": tool_id, "content": [{"text": body}]}}
            if (messages and messages[-1]["role"] == "user"
                    and all("toolResult" in b for b in messages[-1]["content"])):
                messages[-1]["content"].append(block)
            else:
                messages.append({"role": "user", "content": [block]})
            continue

        blocks: list[dict] = []
        if isinstance(content, str):
            if content:
                blocks.append({"text": content})
        elif isinstance(content, list):
            for part in content:
                if isinstance(part, dict) and part.get("type") == "text":
                    blocks.append({"text": part.get("text", "")})
                elif isinstance(part, str):
                    blocks.append({"text": part})

        for tc in m.get("tool_calls") or []:
            fn = tc.get("function") or {}
            name = fn.get("name") or ""
            call_names[tc.get("id", "")] = name
            try:
                args = json.loads(fn.get("arguments") or "{}")
            except json.JSONDecodeError:
                args = {"_raw": fn.get("arguments")}
            blocks.append({"toolUse": {"toolUseId": tc.get("id") or f"call_{len(blocks)}",
                                       "name": name, "input": args}})
        if not blocks:
            blocks = [{"text": ""}]
        messages.append({"role": "assistant" if role == "assistant" else "user",
                         "content": blocks})

    tool_config: dict[str, Any] = {}
    if payload.get("tools"):
        specs = []
        for t in payload["tools"]:
            fn = t.get("function") or t
            specs.append({"toolSpec": {
                "name": fn.get("name", ""),
                "description": fn.get("description", "") or " ",
                "inputSchema": {"json": fn.get("parameters") or {"type": "object", "properties": {}}},
            }})
        if specs:
            tool_config["tools"] = specs
            tc = payload.get("tool_choice")
            if isinstance(tc, str) and tc == "required":
                tool_config["toolChoice"] = {"any": {}}
            elif isinstance(tc, dict) and tc.get("function", {}).get("name"):
                tool_config["toolChoice"] = {"tool": {"name": tc["function"]["name"]}}

    requested = {k: payload.get(k) for k in
                 ("model", "temperature", "top_p", "max_tokens", "seed", "tool_choice")}
    return messages, system_blocks, tool_config, requested

def from_converse(resp: dict[str, Any], model_alias: str) -> dict[str, Any]:
    """Converse response -> OpenAI chat completion shape."""
    out_msg = resp.get("output", {}).get("message", {})
    blocks = out_msg.get("content", []) or []
    text_parts, tool_calls = [], []
    for b in blocks:
        if "text" in b:
            text_parts.append(b["text"])
        elif "toolUse" in b:
            tu = b["toolUse"]
            tool_calls.append({"id": tu.get("toolUseId") or f"call_{len(tool_calls)}",
                               "type": "function",
                               "function": {"name": tu.get("name", ""),
                                            "arguments": json.dumps(tu.get("input", {}),
                                                                    ensure_ascii=False)}})
        # reasoningContent is intentionally NOT merged into the answer text.
    stop = resp.get("stopReason", "end_turn")
    finish = {"end_turn": "stop", "max_tokens": "length", "stop_sequence": "stop",
              "tool_use": "tool_calls", "content_filtered": "content_filter"}.get(stop, "stop")
    msg: dict[str, Any] = {"role": "assistant", "content": "".join(text_parts)}
    if tool_calls:
        msg["tool_calls"] = tool_calls
        finish = "tool_calls"
    u = resp.get("usage", {})
    return {"id": f"chatcmpl-{uuid.uuid4().hex}", "object": "chat.completion",
            "created": int(time.time()), "model": model_alias,
            "choices": [{"index": 0, "message": msg, "finish_reason": finish}],
            "usage": {"prompt_tokens": u.get("inputTokens", 0),
                      "completion_tokens": u.get("outputTokens", 0),
                      "total_tokens": u.get("totalTokens", 0)}}
