#!/usr/bin/env python3
"""Freeze a completed upstream SkillOpt run with Paper 1 lineage metadata."""
from __future__ import annotations

import argparse, hashlib, json, shutil
from pathlib import Path


def digest(path: Path) -> str: return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> None:
    p=argparse.ArgumentParser(); p.add_argument("--root",type=Path,required=True); p.add_argument("--benchmark",required=True); p.add_argument("--split-dir",type=Path,required=True)
    a=p.parse_args(); summary=a.root/"summary.json"; skill=a.root/"best_skill.md"
    if not summary.is_file() or not skill.is_file(): raise SystemExit("SkillOpt run is not complete")
    native=json.loads(summary.read_text()); status=str(native.get("status", "")).lower()
    config=native.get("config", {}); expected=int(config.get("num_epochs", 0))*int(config.get("steps_per_epoch", 0))
    if status and status not in {"complete","completed","success"}: raise SystemExit(f"upstream summary not complete: {status!r}")
    if expected and int(native.get("total_steps", -1)) != expected: raise SystemExit("upstream summary has incomplete step count")
    frozen=a.root/"frozen_candidate"; frozen.mkdir(parents=True,exist_ok=True); dst=frozen/"final_skill.md"; shutil.copy2(skill,dst)
    data={role:{"count":len(json.loads((a.split_dir/role/"items.json").read_text())),"sha256":digest(a.split_dir/role/"items.json")} for role in ("train","method_val")}
    manifest={"status":"frozen","source_method":"SkillOpt","benchmark":a.benchmark,"generation_seed":42,"skill_hash":digest(dst),"entrypoint":str(dst.resolve()),"generation_data":data,"test_loaded":False,"test_evaluated":False,"native_summary":str(summary.resolve())}
    (frozen/"freeze_manifest.json").write_text(json.dumps(manifest,indent=2)+"\n"); print(json.dumps(manifest,indent=2))


if __name__=="__main__": main()
