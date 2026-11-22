"""Fail-closed dependency probe executed inside the BigCodeBench sandbox."""

from __future__ import annotations

import importlib
import json
import platform
import sys
from typing import Any


def module_version(module: Any) -> str | None:
    value = getattr(module, "__version__", None)
    return str(value) if value is not None else None


def main() -> int:
    request = json.loads(sys.stdin.read())
    modules = request.get("modules", [])
    if not isinstance(modules, list) or not all(isinstance(name, str) for name in modules):
        raise ValueError("modules must be a list of import names")

    imported: dict[str, dict[str, str | None]] = {}
    missing: dict[str, str] = {}
    for name in modules:
        try:
            module = importlib.import_module(name)
            imported[name] = {
                "version": module_version(module),
                "path": str(getattr(module, "__file__", None)),
            }
        except Exception as error:  # fail closed and report every missing dependency
            missing[name] = f"{type(error).__name__}: {error}"

    result = {
        "python": platform.python_version(),
        "imported": imported,
        "missing": missing,
    }
    print("BIGCODEBENCH_PREFLIGHT=" + json.dumps(result, sort_keys=True))
    return 1 if missing else 0


if __name__ == "__main__":
    raise SystemExit(main())
