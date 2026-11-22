"""Small deterministic I/O helpers for the clean protocol."""

from __future__ import annotations

import hashlib
import json
import os
import tempfile
from pathlib import Path
from typing import Any


def canonical_json_bytes(value: Any) -> bytes:
    return (json.dumps(value, ensure_ascii=False, indent=2, sort_keys=True) + "\n").encode("utf-8")


def sha256_bytes(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def atomic_write_bytes(path: Path, payload: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=f".{path.name}.", dir=path.parent)
    try:
        with os.fdopen(fd, "wb") as handle:
            handle.write(payload)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp_name, path)
    finally:
        if os.path.exists(tmp_name):
            os.unlink(tmp_name)


def write_json(path: Path, value: Any, *, immutable: bool = False) -> str:
    payload = canonical_json_bytes(value)
    if path.exists():
        if path.read_bytes() == payload:
            return sha256_bytes(payload)
        if immutable:
            raise RuntimeError(f"immutable artifact differs: {path}")
    atomic_write_bytes(path, payload)
    return sha256_bytes(payload)


def atomic_write_text(path: Path, text: str, *, immutable: bool = False) -> str:
    payload = text.encode("utf-8")
    if path.exists():
        if path.read_bytes() == payload:
            return sha256_bytes(payload)
        if immutable:
            raise RuntimeError(f"immutable artifact differs: {path}")
    atomic_write_bytes(path, payload)
    return sha256_bytes(payload)


def tree_hash(root: Path) -> tuple[str, dict[str, str]]:
    files = {
        path.relative_to(root).as_posix(): sha256_file(path)
        for path in sorted(root.rglob("*"))
        if path.is_file() and "__pycache__" not in path.parts and path.suffix not in {".pyc", ".pyo"}
    }
    return sha256_bytes(canonical_json_bytes(files)), files
