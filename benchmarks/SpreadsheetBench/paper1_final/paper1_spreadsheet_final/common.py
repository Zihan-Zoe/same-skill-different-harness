from __future__ import annotations

import hashlib
import json
import os
import shutil
import tempfile
from pathlib import Path
from typing import Any

REPO = Path(__file__).resolve().parents[3]
PACKAGE = Path(__file__).resolve().parent
PROTOCOL = json.loads((PACKAGE / "protocol.json").read_text())
QUALIFICATION = PACKAGE / "qualification/VAL16/S3/qualification_freeze.json"
S2_SUMMARY = QUALIFICATION.parents[1] / "S2/qualification_summary.json"
FINAL_SKILLS = REPO / "outputs/evolution/paper1_final/paper1_final_skills"
REGISTRY = FINAL_SKILLS / "final_skill_registry.json"
TEST_ITEMS = REPO / "SkillBench/datasets/spreadsheetbench/splits/test/items.json"
DATASET = REPO / "data/spreadsheetbench_verified_400/dataset.json"
DEFAULT_ROOT = REPO / "outputs/paper1_final/spreadsheetbench/qwen35_9b_seed42_eval42_repeat3"
ARMS = tuple(PROTOCOL["arms"])
HARNESSES = tuple(PROTOCOL["harnesses"])


def read_json(path: Path) -> Any:
    return json.loads(path.read_text())


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_json(path: Path, value: Any, *, immutable: bool = True) -> str:
    text = json.dumps(value, ensure_ascii=False, indent=2, sort_keys=True) + "\n"
    if path.exists():
        if path.read_text() == text:
            return sha256(path)
        if immutable:
            raise RuntimeError(f"immutable artifact differs: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, raw = tempfile.mkstemp(dir=path.parent, prefix=f".{path.name}.")
    try:
        with os.fdopen(fd, "w") as handle:
            handle.write(text); handle.flush(); os.fsync(handle.fileno())
        os.replace(raw, path)
    finally:
        Path(raw).unlink(missing_ok=True)
    return sha256(path)


def tree_hash(root: Path) -> tuple[str, dict[str, str]]:
    files = {str(p.relative_to(root)): sha256(p) for p in sorted(root.rglob("*")) if p.is_file()}
    value = hashlib.sha256(json.dumps(files, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
    return value, files


def code_tree_hash(root: Path) -> tuple[str, dict[str, str]]:
    """Hash executable protocol sources, excluding archived results and caches."""
    files = {
        str(p.relative_to(root)): sha256(p)
        for p in sorted(root.rglob("*"))
        if p.is_file()
        and "qualification" not in p.relative_to(root).parts
        and "__pycache__" not in p.relative_to(root).parts
        and p.suffix != ".pyc"
    }
    value = hashlib.sha256(
        json.dumps(files, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()
    return value, files


def require_s0(root: Path) -> dict[str, Any]:
    path = root / "S0/freeze_manifest.json"
    if not path.is_file(): raise RuntimeError("run S0 freeze first")
    return read_json(path)


def require_s1(root: Path) -> dict[str, Any]:
    path = root / "S1/freeze_manifest.json"
    if not path.is_file(): raise RuntimeError("run S1 import first")
    return read_json(path)


def freeze_s0(root: Path) -> dict[str, Any]:
    q, s2 = read_json(QUALIFICATION), read_json(S2_SUMMARY)
    if q.get("status") != "qualified_code_and_interface_only" or q.get("task_executions") != 320:
        raise RuntimeError("invalid four-arm S3 qualification")
    if q.get("summary_sha256") != sha256(S2_SUMMARY) or q.get("test_access") is not False:
        raise RuntimeError("qualification lineage mismatch")
    split_rows = read_json(TEST_ITEMS)
    if len(split_rows) != 280: raise RuntimeError("locked TEST280 count mismatch")
    dataset_rows = {str(row["id"]): row for row in read_json(DATASET)}
    split_ids = [str(row["id"]) for row in split_rows]
    missing = [task_id for task_id in split_ids if task_id not in dataset_rows]
    if missing:
        raise RuntimeError(f"TEST280 ids missing from verified dataset: {missing[:10]}")
    # Split manifests intentionally contain only IDs and coarse metadata.
    # Materialize the complete frozen task records required by the qualified
    # harness without changing membership or order.
    rows = [dataset_rows[task_id] for task_id in split_ids]
    required = {"id", "instruction", "spreadsheet_path", "answer_position"}
    malformed = [str(row.get("id")) for row in rows if not required.issubset(row)]
    if malformed:
        raise RuntimeError(f"malformed TEST280 task records: {malformed[:10]}")
    code_hash, code_files = code_tree_hash(PACKAGE)
    snapshot = root / "S0/locked_test/items.json"
    write_json(snapshot, rows)
    result = {
        "schema_version": 1, "status": "frozen", "protocol": PROTOCOL["protocol"],
        "qualification": {"path": str(QUALIFICATION), "sha256": sha256(QUALIFICATION), "s2_sha256": sha256(S2_SUMMARY)},
        "code": {"tree_sha256": code_hash, "files": code_files},
        "locked_test": {"path": str(snapshot), "sha256": sha256(snapshot), "count": 280},
        "generation_seed": 42, "evaluation_seed": 42,
        "s1_evolution_allowed": False, "performance_used_to_change_harness": False,
    }
    write_json(root / "S0/freeze_manifest.json", result)
    return result


def _registry_entries() -> dict[str, dict[str, Any]]:
    records = read_json(REGISTRY)["artifacts"]
    return {str(x["artifact_id"]): x for x in records}


def freeze_s1(root: Path) -> dict[str, Any]:
    require_s0(root)
    entries = _registry_entries()
    specs = {
        "direct_synthesis": ("spreadsheetbench_one_shot_seed42", "document"),
        "skillopt": ("spreadsheetbench_skillopt_seed42_blank_init", "document"),
        "trace2skill": ("spreadsheetbench_trace2skill_seed42", "bundle"),
    }
    arms: dict[str, Any] = {}
    empty = root / "S1/frozen_packages/no_skill/package/SKILL.md"
    empty.parent.mkdir(parents=True, exist_ok=True); empty.touch()
    arms["no_skill"] = {"entrypoint": str(empty), "sha256": sha256(empty), "generation_seed": None}
    for arm, (artifact_id, shape) in specs.items():
        record = entries[artifact_id]
        source = FINAL_SKILLS / record["entrypoint"]
        if sha256(source) != record["entrypoint_sha256"]: raise RuntimeError(f"registry hash mismatch: {arm}")
        package = root / f"S1/frozen_packages/{arm}/package"
        if shape == "bundle":
            source_bundle = FINAL_SKILLS / record["bundle_path"]
            if package.exists():
                current, _ = tree_hash(package); expected, _ = tree_hash(source_bundle)
                if current != expected: raise RuntimeError("existing Trace2Skill package differs")
            else: shutil.copytree(source_bundle, package)
            entry = package / "xlsx/SKILL.md"
        else:
            package.mkdir(parents=True, exist_ok=True); entry = package / "SKILL.md"
            if entry.exists() and sha256(entry) != sha256(source): raise RuntimeError(f"existing {arm} differs")
            if not entry.exists(): shutil.copyfile(source, entry)
        package_sha, package_files = tree_hash(package)
        arms[arm] = {"artifact_id": artifact_id, "entrypoint": str(entry), "sha256": sha256(entry), "package": str(package), "package_sha256": package_sha, "package_files": package_files, "generation_seed": 42, "evolution_repeated": False}
    result = {"schema_version": 1, "status": "frozen", "policy": PROTOCOL["s1_policy"], "arms": arms, "evolution_calls": 0, "test_used_for_selection": False}
    write_json(root / "S1/freeze_manifest.json", result)
    return result
