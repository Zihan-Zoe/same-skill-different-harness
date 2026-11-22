"""Fail closed if the clean protocol imports a historical Paper 1 package."""

from __future__ import annotations

import ast
import importlib
import importlib.metadata
import subprocess
from pathlib import Path

from .paths import PACKAGE
from .recalculation import SYSTEM_PYTHON, find_libreoffice, libreoffice_version


def imported_modules(path: Path) -> set[str]:
    tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    modules: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            modules.update(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module:
            modules.add(node.module)
    return modules


def audit_independent_implementation() -> dict[str, object]:
    forbidden_prefix = "SkillBench.paper1" + "_three_method"
    violations: dict[str, list[str]] = {}
    audited: list[str] = []
    for path in sorted(PACKAGE.rglob("*.py")):
        audited.append(path.relative_to(PACKAGE).as_posix())
        bad = sorted(module for module in imported_modules(path) if module.startswith(forbidden_prefix))
        if bad:
            violations[path.relative_to(PACKAGE).as_posix()] = bad
    if violations:
        raise RuntimeError(f"historical Paper 1 imports are forbidden: {violations}")
    return {
        "status": "pass",
        "audited_python_files": audited,
        "allowed_method_dependencies": ["external SkillOpt", "released Trace2Skill package"],
        "historical_paper1_imports": [],
    }


def audit_spreadsheet_runtime() -> dict[str, object]:
    """Fail closed unless the declared spreadsheet runtime is executable."""
    distributions = {
        "openpyxl": "openpyxl",
        "pandas": "pandas",
        "numpy": "numpy",
        "yaml": "pyyaml",
    }
    packages: dict[str, dict[str, object]] = {}
    failures: list[str] = []
    for module_name, distribution_name in distributions.items():
        try:
            importlib.import_module(module_name)
            packages[module_name] = {
                "ok": True,
                "version": importlib.metadata.version(distribution_name),
            }
        except Exception as error:  # noqa: BLE001
            packages[module_name] = {
                "ok": False,
                "error": f"{type(error).__name__}: {error}",
            }
            failures.append(module_name)

    libreoffice = find_libreoffice()
    if not libreoffice:
        failures.append("libreoffice")
    uno = subprocess.run(
        [SYSTEM_PYTHON, "-c", "import uno"],
        capture_output=True,
        text=True,
        timeout=15,
        check=False,
    )
    if uno.returncode != 0:
        failures.append("python-uno")
    report: dict[str, object] = {
        "status": "pass" if not failures else "fail",
        "packages": packages,
        "libreoffice": {
            "ok": bool(libreoffice),
            "executable": libreoffice,
            "version": libreoffice_version(libreoffice) if libreoffice else "not installed",
        },
        "python_uno": {
            "ok": uno.returncode == 0,
            "python": SYSTEM_PYTHON,
            "stderr": uno.stderr[-1000:],
        },
        "failures": failures,
    }
    if failures:
        raise RuntimeError(f"spreadsheet runtime audit failed: {failures}")
    return report
