"""Independent round-robin proxy that freezes request seed and sampling."""

from __future__ import annotations

import argparse
import hashlib
import json
import threading
import time
import urllib.error
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path


class State:
    def __init__(
        self, endpoints: list[str], seed: int, log_path: Path, upstream_timeout: float
    ) -> None:
        self.endpoints = [endpoint.rstrip("/") for endpoint in endpoints]
        self.seed = seed
        self.log_path = log_path
        self.upstream_timeout = upstream_timeout
        self.counter = 0
        self.lock = threading.Lock()

    def next_endpoint(self) -> str:
        with self.lock:
            endpoint = self.endpoints[self.counter % len(self.endpoints)]
            self.counter += 1
            return endpoint

    def log(self, record: dict) -> None:
        line = json.dumps(record, ensure_ascii=False, sort_keys=True) + "\n"
        with self.lock:
            self.log_path.parent.mkdir(parents=True, exist_ok=True)
            with self.log_path.open("a", encoding="utf-8") as handle:
                handle.write(line)


class Handler(BaseHTTPRequestHandler):
    server_version = "CleanSeedProxy/1"

    @property
    def state(self) -> State:
        return self.server.state  # type: ignore[attr-defined]

    def _forward(self, body: bytes | None = None) -> None:
        endpoint = self.state.next_endpoint()
        request_hash = hashlib.sha256(body or b"").hexdigest()
        if body and self.path.endswith("/chat/completions"):
            payload = json.loads(body)
            payload["seed"] = self.state.seed
            payload["temperature"] = 0.0
            payload["top_p"] = 1.0
            template = payload.setdefault("chat_template_kwargs", {})
            template["enable_thinking"] = False
            body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
            request_hash = hashlib.sha256(body).hexdigest()
        headers = {"Content-Type": "application/json"}
        authorization = self.headers.get("Authorization")
        if authorization:
            headers["Authorization"] = authorization
        request = urllib.request.Request(
            endpoint + self.path,
            data=body,
            headers=headers,
            method=self.command,
        )
        started = time.time()
        status = 502
        response_body = b""
        try:
            with urllib.request.urlopen(request, timeout=self.state.upstream_timeout) as response:
                status = response.status
                response_body = response.read()
        except urllib.error.HTTPError as error:
            status = error.code
            response_body = error.read()
        except Exception as error:  # noqa: BLE001
            response_body = json.dumps({"error": str(error)}).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(response_body)))
        self.end_headers()
        self.wfile.write(response_body)
        self.state.log(
            {
                "time": time.time(),
                "method": self.command,
                "path": self.path,
                "endpoint": endpoint,
                "request_sha256": request_hash,
                "seed": self.state.seed,
                "upstream_timeout_seconds": self.state.upstream_timeout,
                "status": status,
                "elapsed_seconds": round(time.time() - started, 3),
            }
        )

    def do_GET(self) -> None:  # noqa: N802
        self._forward()

    def do_POST(self) -> None:  # noqa: N802
        length = int(self.headers.get("Content-Length") or 0)
        self._forward(self.rfile.read(length))

    def log_message(self, format: str, *args) -> None:  # noqa: A002
        return


class PoolServer(ThreadingHTTPServer):
    request_queue_size = 128
    daemon_threads = True


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=18042)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--endpoints", required=True, help="Comma-separated origins")
    parser.add_argument("--log", type=Path, required=True)
    parser.add_argument("--upstream-timeout", type=float, default=630.0)
    args = parser.parse_args()
    endpoints = [value.strip() for value in args.endpoints.split(",") if value.strip()]
    if not endpoints:
        raise ValueError("at least one endpoint is required")
    server = PoolServer((args.host, args.port), Handler)
    server.state = State(  # type: ignore[attr-defined]
        endpoints, args.seed, args.log, args.upstream_timeout
    )
    server.serve_forever()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
