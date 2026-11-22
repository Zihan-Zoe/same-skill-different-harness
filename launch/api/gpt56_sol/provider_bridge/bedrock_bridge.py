"""Claude provider bridge: OpenAI-compatible localhost endpoint -> Bedrock Converse.

Implements providers/README.md's Provider Bridge Contract:
  * exposes /v1/models and /v1/chat/completions
  * translates roles, content blocks, tool calls, finish reasons, usage
  * preserves message order and text bytes; never summarizes; adds no system prompt
  * writes a sidecar request audit (target model, requested/effective params,
    provider request id, latency, usage, seed support, retries, rate-limit events)
  * redacts authorization headers

Lessons carried over from the earlier SkillOpt run on this account:
  * Credentials are fetched through a REFRESHABLE provider (ada) so a multi-hour
    run survives token expiry instead of melting down in a retry storm.
  * Non-retryable errors (expired/denied credentials, validation) fail FAST and
    loudly; they are never retried and never returned as an empty completion.
  * An empty model response is surfaced as HTTP 502, never as content="", so the
    frozen runner's repair loop cannot be silently corrupted.

Usage:
  PAPER1_MODEL_ID=us.anthropic.claude-sonnet-4-6 \
  SHIM_ADA_ACCOUNT=590918451074 \
  python providers/claude/bedrock_bridge.py --port 9200 \
      --audit outputs/claude/_bridge_audit.jsonl
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import threading
import time
import uuid
from datetime import datetime, timedelta, timezone
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

import boto3
from botocore.config import Config as BotoConfig

# Models that REJECT the temperature parameter outright (measured on this
# account: Bedrock returns ValidationException "`temperature` is deprecated
# for this model"). For these we must omit the field entirely, not clamp it.
# The OpenAI GPT-5.6 family rejects both temperature and top_p the same way;
# the open-weight openai.gpt-oss-* models accept both and are NOT listed here.
TEMPERATURE_DEPRECATED = ("claude-opus-5", "claude-sonnet-5", "claude-opus-4-8", "claude-opus-4-7",
                          "openai.gpt-5.6-sol", "openai.gpt-5.6-luna", "openai.gpt-5.6-terra")
# Errors that must never be retried: retrying them burns money and hides the cause.
FATAL_SUBSTRINGS = ("ExpiredToken", "UnrecognizedClient", "AccessDenied",
                    "ValidationException", "InvalidSignature")
RETRYABLE_SUBSTRINGS = ("ThrottlingException", "TooManyRequests", "ServiceUnavailable",
                        "InternalServerError", "ModelTimeout", "Throttled")


# --------------------------------------------------------------------------- creds
def build_session() -> boto3.Session:
    """Refreshable credentials via `ada`, so long runs survive token expiry."""
    account = os.environ.get("SHIM_ADA_ACCOUNT")
    role = os.environ.get("SHIM_ADA_ROLE", "IibsAdminAccess-DO-NOT-DELETE")
    if not account:
        return boto3.Session()

    from botocore.credentials import RefreshableCredentials
    from botocore.session import get_session

    _refresh_lock = threading.Lock()

    def _refresh() -> dict[str, Any]:
        # Serialise refreshes and tolerate a transient `ada` failure: concurrent
        # invocations race on ~/.aws/credentials and exit non-zero even though
        # the file on disk is still valid. Retry, then fall back to reading the
        # existing file rather than killing every in-flight request.
        with _refresh_lock:
            last = None
            for attempt in range(3):
                r = subprocess.run(
                    ["ada", "credentials", "update", f"--account={account}",
                     "--provider=conduit", f"--role={role}", "--once"],
                    capture_output=True, timeout=180)
                if r.returncode == 0:
                    break
                last = (r.stderr or b"").decode()[:200]
                time.sleep(2 + 3 * attempt)
            else:
                print(f"[bridge] ada refresh failed 3x, reusing on-disk creds: {last}",
                      flush=True)
        import configparser
        cp = configparser.ConfigParser()
        cp.read(os.path.expanduser("~/.aws/credentials"))
        d = cp["default"]
        return {"access_key": d["aws_access_key_id"],
                "secret_key": d["aws_secret_access_key"],
                "token": d.get("aws_session_token"),
                "expiry_time": (datetime.now(timezone.utc) + timedelta(minutes=45)).isoformat()}

    creds = RefreshableCredentials.create_from_metadata(
        metadata=_refresh(), refresh_using=_refresh, method="ada-conduit")
    bs = get_session()
    bs._credentials = creds
    return boto3.Session(botocore_session=bs)


# ------------------------------------------------------------------ translation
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


# ---------------------------------------------------------------------- server
class Bridge(ThreadingHTTPServer):
    daemon_threads = True

    def __init__(self, addr, *, model_id: str, region: str, audit: Path | None,
                 max_retries: int, read_timeout: int, temperature_mode: str):
        super().__init__(addr, Handler)
        self.model_id = model_id
        self.region = region
        self.audit = audit
        self.max_retries = max_retries
        self.temperature_mode = temperature_mode
        self.seed_supported = False   # Bedrock Converse has no seed parameter.
        self.temp_supported = not any(k in model_id for k in TEMPERATURE_DEPRECATED)
        if audit:
            audit.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self.client = build_session().client(
            "bedrock-runtime", region_name=region,
            config=BotoConfig(read_timeout=read_timeout, connect_timeout=15,
                              retries={"max_attempts": 0}))

    def log_audit(self, rec: dict[str, Any]) -> None:
        if not self.audit:
            return
        with self._lock, self.audit.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(rec, ensure_ascii=False, sort_keys=True) + "\n")


class Handler(BaseHTTPRequestHandler):
    server: Bridge
    protocol_version = "HTTP/1.1"

    def log_message(self, *a):  # keep stderr clean
        return

    def _send(self, code: int, obj: Any) -> None:
        body = json.dumps(obj, ensure_ascii=False).encode()
        try:
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
        except (BrokenPipeError, ConnectionResetError):
            pass

    def do_GET(self):
        if self.path.rstrip("/").endswith("/models"):
            self._send(200, {"object": "list", "data": [
                {"id": self.server.model_id, "object": "model", "owned_by": "bedrock-bridge"}]})
        else:
            self._send(404, {"error": "not found"})

    def do_POST(self):
        if not self.path.rstrip("/").endswith("chat/completions"):
            self._send(404, {"error": "bridge only serves chat/completions"})
            return
        raw = self.rfile.read(int(self.headers.get("Content-Length", "0")))
        try:
            payload = json.loads(raw)
        except json.JSONDecodeError:
            self._send(400, {"error": "invalid JSON body"})
            return

        srv = self.server
        messages, system, tool_config, requested = to_converse(payload)

        infer: dict[str, Any] = {}
        if payload.get("max_tokens"):
            infer["maxTokens"] = int(payload["max_tokens"])
        # Anthropic models reject temperature and top_p together
        # ("`temperature` and `top_p` cannot both be specified for this model").
        # The frozen runner sends temperature=0.0 with top_p=1.0. Keep the
        # frozen temperature (it carries the determinism intent) and omit the
        # neutral top_p=1.0, which is a no-op default. Both requested and
        # effective values are recorded, as the contract requires.
        send_temp = srv.temp_supported and srv.temperature_mode != "never"
        req_temp = payload.get("temperature")
        req_top_p = payload.get("top_p")
        omitted: list[str] = []
        if send_temp and req_temp is not None:
            infer["temperature"] = float(req_temp)
            if req_top_p is not None:
                omitted.append("top_p")           # cannot send both
        elif req_top_p is not None and srv.temp_supported:
            infer["topP"] = float(req_top_p)
        if not srv.temp_supported:
            if req_temp is not None:
                omitted.append("temperature")
            if req_top_p is not None:
                omitted.append("top_p")

        kwargs: dict[str, Any] = {"modelId": srv.model_id, "messages": messages,
                                  "inferenceConfig": infer}
        if system:
            kwargs["system"] = system
        if tool_config:
            kwargs["toolConfig"] = tool_config

        effective = {"model_id": srv.model_id, "temperature": infer.get("temperature"),
                     "top_p": infer.get("topP"), "max_tokens": infer.get("maxTokens"),
                     "seed_supported": srv.seed_supported,
                     "temperature_supported": srv.temp_supported,
                     "omitted_params": omitted,
                     "omission_reason": ("provider rejects temperature and top_p together"
                                         if "top_p" in omitted and srv.temp_supported else
                                         "provider deprecates these params"
                                         if omitted else None)}

        retries, rate_limit_events, t0 = 0, 0, time.time()
        last_err = None
        while retries <= srv.max_retries:
            try:
                resp = srv.client.converse(**kwargs)
                out = from_converse(resp, srv.model_id)
                # An empty answer must NEVER be handed back as content="".
                if not out["choices"][0]["message"].get("content") and \
                   not out["choices"][0]["message"].get("tool_calls"):
                    # An empty completion is MODEL behaviour, not a transport
                    # fault: Sonnet 5 spends the whole budget on internal
                    # reasoning and returns stopReason=max_tokens with no text.
                    # Retrying it 5x wasted ~4 minutes per cell and stalled the
                    # run, so surface it immediately as a single failure. It is
                    # still never returned as content="" to the frozen runner.
                    srv.log_audit({"ts": datetime.now(timezone.utc).isoformat(),
                                   "ok": False, "requested": requested,
                                   "effective": effective,
                                   "latency_s": round(time.time() - t0, 2),
                                   "retries": retries, "rate_limit_events": rate_limit_events,
                                   "empty_output_no_retry": True,
                                   "stop_reason": resp.get("stopReason"),
                                   "error": f"empty model output (stopReason={resp.get('stopReason')})"})
                    self._send(502, {"error": {
                        "message": f"empty model output (stopReason={resp.get('stopReason')})",
                        "type": "model_empty_output"}})
                    return
                srv.log_audit({"ts": datetime.now(timezone.utc).isoformat(),
                               "ok": True, "requested": requested, "effective": effective,
                               "provider_request_id": resp.get("ResponseMetadata", {})
                                   .get("RequestId"),
                               "latency_s": round(time.time() - t0, 2),
                               "usage": out["usage"], "finish": out["choices"][0]["finish_reason"],
                               "retries": retries, "rate_limit_events": rate_limit_events,
                               "n_messages": len(messages), "had_tools": bool(tool_config)})
                self._send(200, out)
                return
            except Exception as exc:  # noqa: BLE001
                s = str(exc)
                last_err = s
                if any(k in s for k in FATAL_SUBSTRINGS):
                    break                      # fail fast: never retry these
                if any(k in s for k in RETRYABLE_SUBSTRINGS):
                    rate_limit_events += 1
                retries += 1
                if retries > srv.max_retries:
                    break
                time.sleep(min(2 ** retries, 30))

        srv.log_audit({"ts": datetime.now(timezone.utc).isoformat(), "ok": False,
                       "requested": requested, "effective": effective,
                       "latency_s": round(time.time() - t0, 2), "retries": retries,
                       "rate_limit_events": rate_limit_events, "error": (last_err or "")[:600]})
        self._send(502, {"error": {"message": f"bridge failure: {last_err}",
                                   "type": "provider_error"}})


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=9200)
    ap.add_argument("--model-id", default=os.environ.get("PAPER1_MODEL_ID",
                                                         "us.anthropic.claude-sonnet-4-6"))
    ap.add_argument("--region", default=os.environ.get("AWS_REGION", "us-west-2"))
    ap.add_argument("--audit", type=Path, default=None)
    ap.add_argument("--max-retries", type=int, default=4)
    ap.add_argument("--read-timeout", type=int, default=900)
    ap.add_argument("--temperature-mode", choices=("auto", "never"), default="auto")
    a = ap.parse_args()

    srv = Bridge((a.host, a.port), model_id=a.model_id, region=a.region, audit=a.audit,
                 max_retries=a.max_retries, read_timeout=a.read_timeout,
                 temperature_mode=a.temperature_mode)
    print(json.dumps({"base_url": f"http://{a.host}:{a.port}/v1", "model_id": a.model_id,
                      "region": a.region, "temperature_supported": srv.temp_supported,
                      "seed_supported": srv.seed_supported,
                      "audit": str(a.audit) if a.audit else None}), flush=True)
    srv.serve_forever()
    return 0


if __name__ == "__main__":
    sys.exit(main())
