"""Parallel-safe LibreOffice recalculation for the clean Paper 1 protocol."""

from __future__ import annotations

import hashlib
import json
import os
import posixpath
import re
import shutil
import subprocess
import tempfile
import time
import uuid
import zipfile
from collections import defaultdict
from pathlib import Path
from typing import Any
from xml.etree import ElementTree

from openpyxl.utils.cell import range_boundaries

SYSTEM_PYTHON = "/usr/bin/python3"
UNO_HELPER = Path(__file__).with_name("lo_uno_recalc.py")


class RecalculationError(RuntimeError):
    """Raised when formula caches cannot be verified after recalculation."""

    def __init__(self, message: str, metadata: dict[str, Any] | None = None):
        super().__init__(message)
        self.metadata = metadata or {"ok": False, "error": message}


def file_sha256(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def find_libreoffice(executable: str = "") -> str:
    if executable:
        candidate = shutil.which(executable) if os.path.sep not in executable else executable
        return str(candidate) if candidate and Path(candidate).is_file() else ""
    return shutil.which("libreoffice") or shutil.which("soffice") or ""


def libreoffice_version(executable: str) -> str:
    environment = os.environ.copy()
    environment.pop("LD_LIBRARY_PATH", None)
    try:
        result = subprocess.run(
            [executable, "--version"],
            capture_output=True,
            text=True,
            timeout=15,
            check=False,
            env=environment,
        )
    except (OSError, subprocess.SubprocessError) as error:
        return f"unavailable: {type(error).__name__}: {error}"
    return (result.stdout or result.stderr).strip() or f"unknown (exit {result.returncode})"


_OFFICE_DOCUMENT_RELATIONSHIPS = (
    "http://schemas.openxmlformats.org/officeDocument/2006/relationships"
)
_SPREADSHEETML = "http://schemas.openxmlformats.org/spreadsheetml/2006/main"
_PACKAGE_RELATIONSHIPS = "http://schemas.openxmlformats.org/package/2006/relationships"


def _sheet_members(archive: zipfile.ZipFile) -> tuple[list[str], dict[str, str]]:
    workbook = ElementTree.fromstring(archive.read("xl/workbook.xml"))
    relationships = ElementTree.fromstring(
        archive.read("xl/_rels/workbook.xml.rels")
    )
    targets = {
        relationship.attrib["Id"]: relationship.attrib["Target"]
        for relationship in relationships.findall(
            f"{{{_PACKAGE_RELATIONSHIPS}}}Relationship"
        )
    }
    names: list[str] = []
    members: dict[str, str] = {}
    for sheet in workbook.findall(f"{{{_SPREADSHEETML}}}sheets/{{{_SPREADSHEETML}}}sheet"):
        name = sheet.attrib["name"]
        relationship_id = sheet.attrib[f"{{{_OFFICE_DOCUMENT_RELATIONSHIPS}}}id"]
        target = targets[relationship_id]
        member = target.lstrip("/") if target.startswith("/") else posixpath.join("xl", target)
        member = posixpath.normpath(member)
        if member.startswith("../") or member not in archive.namelist():
            raise RecalculationError(f"invalid worksheet relationship target: {target}")
        names.append(name)
        members[name] = member
    return names, members


def _scored_ranges(sheet_names: list[str], answer_position: str):
    ranges: dict[str, list[tuple[int, int, int, int]]] = defaultdict(list)
    raw_specs: list[str] = []
    current: list[str] = []
    has_explicit_sheets = "!" in (answer_position or "")
    for character in answer_position or "":
        # SpreadsheetBench contains quoted sheet names with commas and one
        # legacy malformed leading quote (Sheet3'!A:G). A comma after the
        # sheet/range separator is therefore a more reliable boundary than
        # generic CSV quote handling.
        is_boundary = character == "," and (
            "!" in current if has_explicit_sheets else True
        )
        if is_boundary:
            raw_specs.append("".join(current))
            current = []
        else:
            current.append(character)
    raw_specs.append("".join(current))
    for raw_spec in raw_specs:
        spec = raw_spec.strip()
        if not spec:
            continue
        if "!" in spec:
            sheet_name, cell_range = spec.split("!", 1)
            sheet_name = sheet_name.strip().strip("'\"").replace("''", "'")
        else:
            if not sheet_names:
                continue
            sheet_name = sheet_names[0]
            cell_range = spec
        cell_range = cell_range.strip().strip("'\"")
        if sheet_name not in sheet_names:
            continue
        shortened_column_range = re.fullmatch(
            r"(\$?[A-Za-z]+)\$?(\d+):\$?(\d+)", cell_range
        )
        if shortened_column_range:
            column, start_row, end_row = shortened_column_range.groups()
            cell_range = f"{column}{start_row}:{column}{end_row}"
        min_column, min_row, max_column, max_row = range_boundaries(cell_range)
        ranges[sheet_name].append(
            (
                min_column or 1,
                min_row or 1,
                max_column or 16_384,
                max_row or 1_048_576,
            )
        )
    return ranges


def _in_ranges(coordinate: str, ranges: list[tuple[int, int, int, int]]) -> bool:
    column, row, _, _ = range_boundaries(coordinate)
    return any(
        min_column <= column <= max_column and min_row <= row <= max_row
        for min_column, min_row, max_column, max_row in ranges
    )


def formula_cache_diagnostics(
    workbook_path: str | Path, answer_position: str
) -> dict[str, Any]:
    """Report formula/cache state in evaluator-scored cells from OOXML.

    Direct OOXML inspection avoids loading large SpreadsheetBench workbooks
    twice and recognizes ordinary, shared, and array formulas uniformly.
    """
    formula_cells: list[str] = []
    missing_cache_cells: list[str] = []
    with zipfile.ZipFile(workbook_path) as archive:
        sheet_names, sheet_members = _sheet_members(archive)
        ranges = _scored_ranges(sheet_names, answer_position)
        for sheet_name, scored_ranges in ranges.items():
            with archive.open(sheet_members[sheet_name]) as worksheet:
                for _, cell in ElementTree.iterparse(worksheet, events=("end",)):
                    if cell.tag != f"{{{_SPREADSHEETML}}}c":
                        continue
                    cell_name = cell.attrib.get("r", "")
                    if not cell_name or not _in_ranges(cell_name, scored_ranges):
                        cell.clear()
                        continue
                    formula = cell.find(f"{{{_SPREADSHEETML}}}f")
                    if formula is not None:
                        coordinate = f"{sheet_name}!{cell_name}"
                        formula_cells.append(coordinate)
                        cached = cell.find(f"{{{_SPREADSHEETML}}}v")
                        if cached is None or cached.text is None:
                            missing_cache_cells.append(coordinate)
                    cell.clear()
    return {
        "formula_cell_count": len(formula_cells),
        "missing_cache_count": len(missing_cache_cells),
        "formula_cells": formula_cells,
        "missing_cache_cells": missing_cache_cells,
    }


def _parse_helper_output(stdout: str) -> dict[str, Any]:
    for line in reversed(stdout.splitlines()):
        try:
            value = json.loads(line)
        except json.JSONDecodeError:
            continue
        if isinstance(value, dict):
            return value
    return {}


def recalculate_for_evaluation(
    workbook_path: str | Path,
    answer_position: str,
    *,
    executable: str = "",
    timeout_seconds: int = 120,
) -> dict[str, Any]:
    """Recalculate scored formulas and fail closed if any cache remains missing.

    Every invocation gets a unique LibreOffice profile and UNO pipe. The input
    workbook is copied, recalculated, verified, and only then atomically replaces
    the evaluator artifact.
    """
    path = Path(workbook_path).resolve()
    if not path.is_file():
        raise FileNotFoundError(path)
    try:
        before = formula_cache_diagnostics(path, answer_position)
    except Exception as error:  # malformed/non-XLSX output must fail closed
        metadata = {
            "required": False,
            "attempted": False,
            "ok": False,
            "formula_count": 0,
            "missing_cache_count_after": 0,
            "timeout_seconds": timeout_seconds,
            "profile_isolation": "per-invocation UserInstallation",
            "ld_library_path_removed": True,
            "atomic_replace": False,
            "elapsed_seconds": 0.0,
            "error": f"invalid workbook: {type(error).__name__}: {error}",
        }
        raise RecalculationError(metadata["error"], metadata) from error
    metadata: dict[str, Any] = {
        "required": bool(before["formula_cell_count"]),
        "attempted": False,
        "ok": not bool(before["formula_cell_count"]),
        "formula_count": before["formula_cell_count"],
        "recalculation_return_code": None,
        "libreoffice_exit_code": None,
        "missing_cache_count_after": before["missing_cache_count"],
        "timeout_seconds": timeout_seconds,
        "profile_isolation": "per-invocation UserInstallation",
        "ld_library_path_removed": True,
        "atomic_replace": True,
        "before": before,
        "after": before,
        "sha256_before": file_sha256(path),
        "sha256_after": file_sha256(path),
        "elapsed_seconds": 0.0,
        "error": "",
    }
    if not before["formula_cell_count"]:
        return metadata

    resolved = find_libreoffice(executable)
    metadata["executable"] = resolved
    if not resolved:
        metadata["error"] = "LibreOffice executable was not found"
        raise RecalculationError(metadata["error"], metadata)
    metadata["version"] = libreoffice_version(resolved)
    if not Path(SYSTEM_PYTHON).is_file():
        metadata["error"] = f"system Python with UNO is missing: {SYSTEM_PYTHON}"
        raise RecalculationError(metadata["error"], metadata)
    if not UNO_HELPER.is_file():
        metadata["error"] = f"UNO helper is missing: {UNO_HELPER}"
        raise RecalculationError(metadata["error"], metadata)

    started = time.monotonic()
    working_handle = tempfile.NamedTemporaryFile(
        prefix=f".{path.stem}.recalc-", suffix=".xlsx", dir=path.parent, delete=False
    )
    working_path = Path(working_handle.name)
    working_handle.close()
    shutil.copy2(path, working_path)
    office_process: subprocess.Popen[str] | None = None
    try:
        with tempfile.TemporaryDirectory(prefix="paper1_clean_lo_") as raw_root:
            root = Path(raw_root)
            profile = root / "profile"
            config = root / "config"
            cache = root / "cache"
            runtime = root / "runtime"
            for directory in (profile, config, cache, runtime):
                directory.mkdir()
            runtime.chmod(0o700)
            pipe_name = f"paper1_clean_{uuid.uuid4().hex}"
            metadata["uno_pipe"] = pipe_name
            metadata["profile_id"] = root.name
            environment = os.environ.copy()
            environment.pop("LD_LIBRARY_PATH", None)
            environment.update(
                {
                    "XDG_CONFIG_HOME": str(config),
                    "XDG_CACHE_HOME": str(cache),
                    "XDG_RUNTIME_DIR": str(runtime),
                    "SAL_USE_VCLPLUGIN": "svp",
                }
            )
            office_command = [
                resolved,
                f"-env:UserInstallation={profile.resolve().as_uri()}",
                "--headless",
                "--invisible",
                "--nologo",
                "--nodefault",
                "--nofirststartwizard",
                "--nolockcheck",
                "--norestore",
                f"--accept=pipe,name={pipe_name};urp;StarOffice.ComponentContext",
            ]
            metadata["attempted"] = True
            office_process = subprocess.Popen(
                office_command,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                env=environment,
            )
            helper = subprocess.run(
                [
                    SYSTEM_PYTHON,
                    str(UNO_HELPER),
                    "--pipe",
                    pipe_name,
                    "--workbook",
                    str(working_path),
                    "--timeout-seconds",
                    str(min(timeout_seconds, 30)),
                ],
                capture_output=True,
                text=True,
                timeout=timeout_seconds,
                check=False,
                env=environment,
            )
            helper_record = _parse_helper_output(helper.stdout)
            metadata["helper"] = helper_record
            metadata["recalculation_return_code"] = helper.returncode
            if helper.returncode != 0 or not helper_record.get("ok"):
                detail = (helper.stdout + "\n" + helper.stderr).strip()
                raise RecalculationError(
                    f"UNO helper failed with exit {helper.returncode}: {detail[:2000]}"
                )
            try:
                office_stdout, office_stderr = office_process.communicate(timeout=10)
            except subprocess.TimeoutExpired:
                office_process.terminate()
                office_stdout, office_stderr = office_process.communicate(timeout=5)
            metadata["libreoffice_exit_code"] = office_process.returncode
            metadata["libreoffice_stderr"] = office_stderr[-2000:]
            metadata["libreoffice_stdout"] = office_stdout[-2000:]

        after = formula_cache_diagnostics(working_path, answer_position)
        metadata["after"] = after
        metadata["missing_cache_count_after"] = after["missing_cache_count"]
        if after["formula_cell_count"] != before["formula_cell_count"]:
            raise RecalculationError("formula count changed during LibreOffice recalculation")
        if after["missing_cache_count"]:
            raise RecalculationError(
                f"formula cache still missing in {after['missing_cache_count']} scored cells"
            )
        os.replace(working_path, path)
        metadata["sha256_after"] = file_sha256(path)
        metadata["ok"] = True
        return metadata
    except Exception as error:
        metadata["error"] = f"{type(error).__name__}: {error}"
        raise RecalculationError(metadata["error"], metadata) from error
    finally:
        if office_process is not None and office_process.poll() is None:
            office_process.terminate()
            try:
                office_process.wait(timeout=5)
            except subprocess.TimeoutExpired:
                office_process.kill()
                office_process.wait(timeout=5)
        working_path.unlink(missing_ok=True)
        metadata["elapsed_seconds"] = round(time.monotonic() - started, 3)
