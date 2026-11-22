from __future__ import annotations

import argparse
import json
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

from .val16_protocol.harness import configure_external_target, run_task
from .common import ARMS, DEFAULT_ROOT, HARNESSES, PROTOCOL, read_json, require_s0, require_s1, write_json


def run(root: Path, arm: str, repeat: int, base_url: str, workers: int) -> dict:
    s0, s1 = require_s0(root), require_s1(root)
    if arm not in ARMS or repeat not in PROTOCOL["repeats"]: raise ValueError("invalid arm/repeat")
    rows = read_json(Path(s0["locked_test"]["path"]))
    arm_record = s1["arms"][arm]
    package = Path(arm_record.get("package") or Path(arm_record["entrypoint"]).parent)
    runtime = configure_external_target(base_url)
    work = [(h, item, root / f"S4/eval_seed_42/{h}/repeat_{repeat}/{arm}/{item['id']}") for h in HARNESSES for item in rows]
    results = []
    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures = {pool.submit(run_task, item=item, harness=h, package=package, out_dir=out): (h, str(item["id"])) for h, item, out in work}
        for index, future in enumerate(as_completed(futures), 1):
            results.append(future.result())
            if index % 50 == 0 or index == len(work): print(f"{arm}/repeat{repeat}: {index}/{len(work)}", flush=True)
    cells = {}
    for h in HARNESSES:
        selected = [x for x in results if x["harness"] == h]
        cells[h] = {"count": len(selected), "hard_mean": sum(x["hard"] for x in selected)/len(selected), "errors": sum(bool(x.get("error")) for x in selected)}
    summary = {"schema_version": 1, "status": "complete", "arm": arm, "generation_seed": None if arm == "no_skill" else 42, "evaluation_seed": 42, "repeat": repeat, "task_executions": len(results), "runtime": runtime, "cells": cells}
    # Summaries are derived from immutable task results and are atomically
    # replaceable when a quarantined failed task is repaired.
    write_json(root / f"S4/summaries/{arm}_repeat{repeat}.json", summary, immutable=False)
    return summary


def main(argv=None):
    p=argparse.ArgumentParser(); p.add_argument("--root",type=Path,default=DEFAULT_ROOT); p.add_argument("--arm",choices=ARMS,required=True); p.add_argument("--repeat",type=int,choices=(1,2,3),required=True); p.add_argument("--base-url",required=True); p.add_argument("--workers",type=int,default=24)
    print(json.dumps(run(**vars(p.parse_args(argv))),indent=2)); return 0

if __name__ == "__main__": raise SystemExit(main())
