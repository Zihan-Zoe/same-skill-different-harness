"""LibreOffice formula recalculation and cache diagnostics for SpreadsheetBench."""
from __future__ import annotations

import hashlib
import os
import shutil
import subprocess
import tempfile
import time
from pathlib import Path
from typing import Any

import openpyxl

from benchmark_selection.envs.spreadsheetbench.evaluator import _generate_cell_names


def file_sha256(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def find_libreoffice(executable: str = "") -> str:
    if executable:
        resolved = shutil.which(executable) if os.path.sep not in executable else executable
        return str(resolved) if resolved and os.path.isfile(resolved) else ""
    return shutil.which("libreoffice") or shutil.which("soffice") or ""


def libreoffice_version(executable: str = "") -> str:
    resolved = find_libreoffice(executable)
    if not resolved:
        return "not installed"
    try:
        result = subprocess.run(
            [resolved, "--version"],
            capture_output=True,
            text=True,
            timeout=15,
            check=False,
        )
    except (OSError, subprocess.SubprocessError) as exc:
        return f"unavailable: {type(exc).__name__}: {exc}"
    output = (result.stdout or result.stderr).strip()
    return output or f"unknown (exit {result.returncode})"


def recalculate_workbook(
    workbook_path: str | Path,
    *,
    executable: str = "",
    timeout_seconds: int = 120,
    required: bool = True,
) -> dict[str, Any]:
    """Open and resave an xlsx with headless LibreOffice to refresh formula caches."""
    path = Path(workbook_path).resolve()
    metadata: dict[str, Any] = {
        "attempted": True,
        "ok": False,
        "path": str(path),
        "executable": "",
        "version": "",
        "timeout_seconds": timeout_seconds,
        "elapsed_seconds": 0.0,
        "error": "",
    }
    resolved = find_libreoffice(executable)
    metadata["executable"] = resolved
    metadata["version"] = libreoffice_version(resolved)
    if not resolved:
        metadata["error"] = "LibreOffice executable was not found."
        if required:
            raise RuntimeError(metadata["error"])
        return metadata
    if not path.is_file():
        metadata["error"] = f"Workbook does not exist: {path}"
        if required:
            raise FileNotFoundError(metadata["error"])
        return metadata
    if path.suffix.lower() != ".xlsx":
        metadata["error"] = f"Only .xlsx recalculation is supported: {path}"
        if required:
            raise ValueError(metadata["error"])
        return metadata

    started = time.monotonic()
    try:
        with tempfile.TemporaryDirectory(prefix="spreadsheetbench_lo_") as temp_root:
            root = Path(temp_root)
            output_dir = root / "output"
            profile_dir = root / "profile"
            home_dir = root / "home"
            config_dir = root / "config"
            cache_dir = root / "cache"
            runtime_dir = root / "runtime"
            output_dir.mkdir()
            profile_dir.mkdir()
            home_dir.mkdir()
            config_dir.mkdir()
            cache_dir.mkdir()
            runtime_dir.mkdir(mode=0o700)
            command = [
                resolved,
                f"-env:UserInstallation={profile_dir.resolve().as_uri()}",
                "--headless",
                "--convert-to",
                "xlsx",
                "--outdir",
                str(output_dir),
                str(path),
            ]
            environment = os.environ.copy()
            environment.update(
                {
                    "HOME": str(home_dir),
                    "XDG_CONFIG_HOME": str(config_dir),
                    "XDG_CACHE_HOME": str(cache_dir),
                    "XDG_RUNTIME_DIR": str(runtime_dir),
                }
            )
            result = subprocess.run(
                command,
                capture_output=True,
                text=True,
                timeout=timeout_seconds,
                check=False,
                env=environment,
            )
            converted = output_dir / path.name
            if result.returncode != 0 or not converted.is_file():
                detail = (result.stdout + "\n" + result.stderr).strip()
                metadata["error"] = (
                    f"LibreOffice conversion failed with exit {result.returncode}: "
                    f"{detail[:2000]}"
                )
            else:
                os.replace(converted, path)
                metadata["ok"] = True
    except (OSError, subprocess.SubprocessError) as exc:
        metadata["error"] = f"{type(exc).__name__}: {exc}"
    finally:
        metadata["elapsed_seconds"] = round(time.monotonic() - started, 3)

    if required and not metadata["ok"]:
        raise RuntimeError(metadata["error"] or "LibreOffice recalculation failed.")
    return metadata


def formula_cache_diagnostics(
    workbook_path: str | Path,
    answer_position: str,
) -> dict[str, Any]:
    """Inspect formulas and cached values only in evaluator-scored cells."""
    path = str(workbook_path)
    formula_wb = openpyxl.load_workbook(path, data_only=False)
    value_wb = openpyxl.load_workbook(path, data_only=True)
    formula_cells: list[str] = []
    missing_cache_cells: list[str] = []
    try:
        for raw_range in (answer_position or "").split(","):
            raw_range = raw_range.strip()
            if not raw_range:
                continue
            if "!" in raw_range:
                sheet_name, cell_range = raw_range.split("!", 1)
                sheet_name = sheet_name.strip().strip("'\"")
            else:
                sheet_name = formula_wb.sheetnames[0]
                cell_range = raw_range
            cell_range = cell_range.strip().strip("'\"")
            if sheet_name not in formula_wb.sheetnames:
                continue
            for cell_name in _generate_cell_names(cell_range):
                formula_value = formula_wb[sheet_name][cell_name].value
                if not (isinstance(formula_value, str) and formula_value.startswith("=")):
                    continue
                coordinate = f"{sheet_name}!{cell_name}"
                formula_cells.append(coordinate)
                if value_wb[sheet_name][cell_name].value is None:
                    missing_cache_cells.append(coordinate)
    finally:
        formula_wb.close()
        value_wb.close()
    return {
        "formula_cell_count": len(formula_cells),
        "missing_cache_count": len(missing_cache_cells),
        "formula_cells": formula_cells,
        "missing_cache_cells": missing_cache_cells,
    }
