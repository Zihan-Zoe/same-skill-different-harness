#!/usr/bin/python3
"""Recalculate and atomically save one workbook through a running UNO server.

This helper intentionally runs with the system Python because Ubuntu installs
LibreOffice's ``uno`` module in ``/usr/lib/python3/dist-packages`` rather than
in the project's uv environment.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import uno
from com.sun.star.beans import PropertyValue


def _property(name: str, value: object) -> PropertyValue:
    prop = PropertyValue()
    prop.Name = name
    prop.Value = value
    return prop


def _connect(pipe_name: str, timeout_seconds: float):
    local_context = uno.getComponentContext()
    resolver = local_context.ServiceManager.createInstanceWithContext(
        "com.sun.star.bridge.UnoUrlResolver", local_context
    )
    url = f"uno:pipe,name={pipe_name};urp;StarOffice.ComponentContext"
    deadline = time.monotonic() + timeout_seconds
    last_error: Exception | None = None
    while time.monotonic() < deadline:
        try:
            return resolver.resolve(url)
        except Exception as error:  # UNO raises generated exception classes.
            last_error = error
            time.sleep(0.1)
    raise RuntimeError(f"UNO connection timed out: {last_error}")


def recalculate(path: Path, pipe_name: str, timeout_seconds: float) -> dict[str, object]:
    context = _connect(pipe_name, timeout_seconds)
    service_manager = context.ServiceManager
    desktop = service_manager.createInstanceWithContext("com.sun.star.frame.Desktop", context)
    document = None
    started = time.monotonic()
    try:
        properties = (
            _property("Hidden", True),
            _property("ReadOnly", False),
            _property("UpdateDocMode", 3),  # FULL_UPDATE
            _property("MacroExecutionMode", 0),  # NEVER_EXECUTE
        )
        document = desktop.loadComponentFromURL(
            uno.systemPathToFileUrl(str(path.resolve())), "_blank", 0, properties
        )
        if document is None:
            raise RuntimeError("LibreOffice returned no spreadsheet document")
        if hasattr(document, "enableAutomaticCalculation"):
            document.enableAutomaticCalculation(True)
        document.calculateAll()
        document.store()
        document.close(True)
        document = None
        return {
            "ok": True,
            "elapsed_seconds": round(time.monotonic() - started, 3),
            "path": str(path.resolve()),
        }
    finally:
        if document is not None:
            try:
                document.close(True)
            except Exception:
                pass
        try:
            desktop.terminate()
        except Exception:
            pass


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--pipe", required=True)
    parser.add_argument("--workbook", type=Path, required=True)
    parser.add_argument("--timeout-seconds", type=float, default=30.0)
    args = parser.parse_args()
    try:
        result = recalculate(args.workbook, args.pipe, args.timeout_seconds)
    except Exception as error:
        print(
            json.dumps(
                {"ok": False, "error": f"{type(error).__name__}: {error}"},
                sort_keys=True,
            )
        )
        return 1
    print(json.dumps(result, sort_keys=True))
    return 0


if __name__ == "__main__":
    sys.exit(main())
