"""S0: freeze non-full infrastructure without materializing final-test rows."""

from __future__ import annotations

import shutil
import subprocess
from pathlib import Path
from typing import Any

from . import PROTOCOL_ID
from .dependency_audit import audit_independent_implementation, audit_spreadsheet_runtime
from .io_utils import read_json, sha256_file, tree_hash, write_json
from .paths import (
    DATASET,
    EXTERNAL_SKILLOPT,
    EXTERNAL_TRACE2SKILL,
    PACKAGE,
    PROTOCOL,
    SKILLOPT_SPLIT_MANIFEST,
    SKILLOPT_SPLIT_ROOT,
    TRACE2SKILL_RELEASED,
)

NONFULL_PARTITIONS = ("skillopt_train", "method_val24", "harness_val16")
SOURCE_ROLES = {
    "skillopt_train": ("train",),
    "method_val24": (
        "native_selection_val",
        "h3_guard_val",
        "unused_val_reserve",
    ),
    "harness_val16": ("common_eval_val",),
    "test": ("test",),
}
EXPECTED_SPLIT_ID = "skillbench_paper1_spreadsheetbench_80_8_8_16_8_locked280_v1"


def _git(path: Path, *args: str) -> str:
    result = subprocess.run(
        ["git", "-C", str(path), *args],
        check=True,
        capture_output=True,
        text=True,
    )
    return result.stdout.strip()


def _external_source(name: str, path: Path) -> dict[str, Any]:
    tracked_diff = _git(path, "status", "--porcelain", "--untracked-files=no")
    if tracked_diff:
        raise RuntimeError(f"pinned external {name} has tracked modifications")
    return {
        "name": name,
        "path": str(path),
        "commit": _git(path, "rev-parse", "HEAD"),
        "tracked_files_clean": True,
        "untracked_files_excluded_from_dependency": True,
    }


def _source_path(record: dict[str, Any]) -> Path:
    prefix = "datasets/spreadsheetbench/"
    relative = str(record["path"])
    if not relative.startswith(prefix):
        raise RuntimeError(f"unexpected SkillOpt split path: {relative}")
    return SKILLOPT_SPLIT_ROOT / relative.removeprefix(prefix)


def _partition(name: str) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    split_manifest = read_json(SKILLOPT_SPLIT_MANIFEST)
    rows: list[dict[str, Any]] = []
    sources = []
    for role in SOURCE_ROLES[name]:
        record = split_manifest["roles"][role]
        path = _source_path(record)
        if sha256_file(path) != record["sha256"]:
            raise RuntimeError(f"SkillOpt source partition hash mismatch: {role}")
        source_rows = read_json(path)
        if len(source_rows) != record["count"]:
            raise RuntimeError(f"SkillOpt source partition count mismatch: {role}")
        rows.extend(source_rows)
        sources.append(
            {
                "role": role,
                "count": record["count"],
                "path": str(path),
                "sha256": record["sha256"],
            }
        )
    return rows, {"count": len(rows), "source_roles": sources}


def _validate_source_split(split_manifest: dict[str, Any]) -> None:
    if split_manifest.get("manifest_id") != EXPECTED_SPLIT_ID:
        raise RuntimeError("unexpected SkillOpt split manifest")
    dataset = read_json(DATASET)
    dataset_by_id = {str(row["id"]): row for row in dataset}
    if len(dataset_by_id) != len(dataset):
        raise RuntimeError("verified dataset contains duplicate IDs")

    all_rows: list[dict[str, Any]] = []
    development_rows: list[dict[str, Any]] = []
    for role in split_manifest["roles"]:
        record = split_manifest["roles"][role]
        path = _source_path(record)
        if sha256_file(path) != record["sha256"]:
            raise RuntimeError(f"SkillOpt source partition hash mismatch: {role}")
        role_rows = read_json(path)
        if len(role_rows) != record["count"]:
            raise RuntimeError(f"SkillOpt source partition count mismatch: {role}")
        all_rows.extend(role_rows)
        if role != "test":
            development_rows.extend(role_rows)

    all_ids = [str(row["id"]) for row in all_rows]
    if len(all_ids) != 400 or len(set(all_ids)) != 400:
        raise RuntimeError("SkillOpt split must contain 400 unique task IDs")
    if set(all_ids) != set(dataset_by_id):
        raise RuntimeError("SkillOpt split IDs differ from the verified dataset")
    if any(dataset_by_id[str(row["id"])] != row for row in development_rows):
        raise RuntimeError("SkillOpt development rows differ from the verified dataset")


def _freeze_partition(root: Path, name: str) -> dict[str, Any]:
    rows, source_record = _partition(name)
    path = root / "S0/materialized" / name / "items.json"
    digest = write_json(path, rows, immutable=True)
    return {
        "count": len(rows),
        "path": str(path),
        "sha256": digest,
        "source_roles": source_record["source_roles"],
    }


def _materialize_external_skillopt_split(root: Path) -> dict[str, Any]:
    train = read_json(root / "S0/materialized/skillopt_train/items.json")
    val = read_json(root / "S0/materialized/method_val24/items.json")
    split = root / "S0/method_split"
    records = {}
    for role, rows in (("train", train), ("val", val), ("test", [])):
        path = split / role / "items.json"
        records[role] = {
            "count": len(rows),
            "path": str(path),
            "sha256": write_json(path, rows, immutable=True),
        }
    return records


def freeze_nonfull(
    root: Path, *, gpu_indices: tuple[int, ...] = (0,)
) -> dict[str, Any]:
    root = root.resolve()
    if not gpu_indices or len(set(gpu_indices)) != len(gpu_indices):
        raise ValueError("gpu_indices must be non-empty and unique")
    if any(index < 0 for index in gpu_indices):
        raise ValueError("gpu_indices must be non-negative")
    if any((root / phase).exists() for phase in ("S1", "S2", "S3", "S4")):
        raise RuntimeError("S0 cannot be changed after a later phase exists")
    protocol = read_json(PROTOCOL)
    if protocol["protocol_id"] != f"{PROTOCOL_ID}_nonfull":
        raise RuntimeError("protocol ID mismatch")

    split_manifest = read_json(SKILLOPT_SPLIT_MANIFEST)
    _validate_source_split(split_manifest)
    audit = audit_independent_implementation()
    spreadsheet_runtime = audit_spreadsheet_runtime()
    package_hash, package_files = tree_hash(PACKAGE)
    release_hash, release_files = tree_hash(TRACE2SKILL_RELEASED)
    partitions = {name: _freeze_partition(root, name) for name in NONFULL_PARTITIONS}
    method_split = _materialize_external_skillopt_split(root)

    direct_catalog = read_json(root / "S0/materialized/skillopt_train/items.json") + read_json(
        root / "S0/materialized/method_val24/items.json"
    )
    catalog_path = root / "S0/materialized/direct_synthesis_catalog104/items.json"
    catalog_sha = write_json(catalog_path, direct_catalog, immutable=True)
    test_record = split_manifest["roles"]["test"]
    test_source_path = _source_path(test_record)

    protocol_copy = root / "S0/frozen_protocol_nonfull.json"
    shutil.copyfile(PROTOCOL, protocol_copy) if not protocol_copy.exists() else None
    if sha256_file(protocol_copy) != sha256_file(PROTOCOL):
        raise RuntimeError("frozen protocol differs")

    manifest = {
        "schema_version": 1,
        "protocol_id": protocol["protocol_id"],
        "status": "nonfull_infrastructure_frozen_test_locked",
        "independent_implementation_audit": audit,
        "spreadsheet_runtime_audit": spreadsheet_runtime,
        "formula_recalculation": {
            "policy": "common to native SkillOpt S1 scoring and every arm/H0-H4 before evaluator access",
            "implementation": "isolated LibreOffice UNO open/calculateAll/store",
            "profile_isolation": "unique UserInstallation per invocation",
            "environment": "LD_LIBRARY_PATH removed; SAL_USE_VCLPLUGIN=svp",
            "verification": "fail closed unless every scored formula has a cached value",
            "atomic_write": True,
            "released_trace2skill_recalc_trusted": False,
            "external_skillopt_modified": False,
            "skillopt_adapter": "skillopt_entry.py runtime evaluator wrapping",
        },
        "runtime_parallelism": {
            "gpu_indices": list(gpu_indices),
            "endpoint_count": len(gpu_indices),
            "workers": 24,
            "max_num_seqs": 24,
            "request_seed": 42,
            "vllm_server_seed": 42,
            "proxy_upstream_timeout_seconds": 630,
            "qwen_request_timeout_seconds": 660,
            "skillopt_outer_task_timeout_seconds": 1800,
            "skillopt_internal_task_timeout_seconds": 1440,
            "skillopt_cleanup_grace_seconds": 360,
        },
        "code": {"tree_sha256": package_hash, "files": package_files},
        "protocol": {"path": str(protocol_copy), "sha256": sha256_file(protocol_copy)},
        "dataset": {
            "path": str(DATASET),
            "sha256": sha256_file(DATASET),
            "source_split_manifest": {
                "id": split_manifest["manifest_id"],
                "path": str(SKILLOPT_SPLIT_MANIFEST),
                "sha256": sha256_file(SKILLOPT_SPLIT_MANIFEST),
            },
            "partitions": partitions,
            "direct_synthesis_catalog104": {
                "count": len(direct_catalog),
                "path": str(catalog_path),
                "sha256": catalog_sha,
            },
            "external_skillopt_split": method_split,
            "locked_test": {
                "count": test_record["count"],
                "redacted_manifest_path": str(test_source_path),
                "redacted_manifest_sha256": test_record["sha256"],
                "rows_materialized_in_run": 0,
                "model_access": False,
            },
        },
        "external_dependencies": {
            "skillopt": _external_source("SkillOpt", EXTERNAL_SKILLOPT),
            "trace2skill": _external_source("Trace2Skill", EXTERNAL_TRACE2SKILL),
            "trace2skill_released_35b": {
                "path": str(TRACE2SKILL_RELEASED),
                "tree_sha256": release_hash,
                "files": release_files,
                "retrieval": False,
                "loading": "same complete fixed package for every task",
            },
        },
    }
    path = root / "S0/freeze_manifest.json"
    write_json(path, manifest, immutable=True)
    return manifest
