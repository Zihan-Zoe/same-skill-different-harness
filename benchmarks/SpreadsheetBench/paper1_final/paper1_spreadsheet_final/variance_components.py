"""H2-only eval-seed/repeat diagnostic for variance-component analysis."""

from __future__ import annotations

import argparse
import json
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

from .common import DEFAULT_ROOT, PROTOCOL, read_json, require_s0, require_s1, sha256, write_json
from .val16_protocol.harness import configure_external_target, run_task

ARMS = ("no_skill", "skillopt")
HARNESS = "H2"
DEFAULT_OUTPUT = DEFAULT_ROOT.parent / "h2_variance_components_eval42_44_v1"


def run_cell(
    *, source_root: Path, output_root: Path, eval_seed: int, repeat: int,
    base_url: str, workers: int,
) -> dict:
    if eval_seed not in (43, 44) or repeat not in (1, 2, 3):
        raise ValueError("this supplement run accepts eval_seed 43/44 and repeat 1/2/3")
    s0, s1 = require_s0(source_root), require_s1(source_root)
    rows = read_json(Path(s0["locked_test"]["path"]))
    if len(rows) != 280:
        raise RuntimeError(f"expected frozen TEST280, found {len(rows)}")
    runtime = configure_external_target(base_url)
    runtime["request_seed"] = eval_seed
    runtime["seed_injection"] = "dedicated clean seeded proxy"
    cell_root = output_root / f"eval_seed_{eval_seed}" / f"repeat_{repeat}"
    manifest = {
        "schema_version": 1,
        "status": "running",
        "diagnostic": "H2 eval-seed versus repeat variance components",
        "source_root": str(source_root),
        "output_root": str(output_root),
        "generation_seed": 42,
        "evaluation_seed": eval_seed,
        "repeat": repeat,
        "harness": HARNESS,
        "arms": list(ARMS),
        "task_count_per_arm": len(rows),
        "expected_executions": len(ARMS) * len(rows),
        "workers": workers,
        "runtime": runtime,
        "locked_test_sha256": sha256(Path(s0["locked_test"]["path"])),
        "skillopt_sha256": s1["arms"]["skillopt"]["sha256"],
    }
    write_json(cell_root / "run_manifest.json", manifest, immutable=False)
    summaries = []
    for arm in ARMS:
        arm_record = s1["arms"][arm]
        package = Path(arm_record.get("package") or Path(arm_record["entrypoint"]).parent)
        work = [(item, cell_root / arm / str(item["id"])) for item in rows]
        results = []
        with ThreadPoolExecutor(max_workers=workers) as pool:
            futures = {
                pool.submit(run_task, item=item, harness=HARNESS, package=package, out_dir=out): str(item["id"])
                for item, out in work
            }
            for index, future in enumerate(as_completed(futures), 1):
                results.append(future.result())
                if index % 25 == 0 or index == len(work):
                    print(f"seed{eval_seed}/repeat{repeat}/{arm}: {index}/{len(work)}", flush=True)
        summary = {
            "schema_version": 1,
            "status": "complete",
            "arm": arm,
            "generation_seed": None if arm == "no_skill" else 42,
            "evaluation_seed": eval_seed,
            "repeat": repeat,
            "harness": HARNESS,
            "task_executions": len(results),
            "hard_mean": sum(x["hard"] for x in results) / len(results),
            "errors": sum(bool(x.get("error")) for x in results),
        }
        write_json(cell_root / f"summary_{arm}.json", summary, immutable=False)
        summaries.append(summary)
    manifest["status"] = "complete"
    manifest["summaries"] = summaries
    manifest["task_executions"] = sum(x["task_executions"] for x in summaries)
    manifest["errors"] = sum(x["errors"] for x in summaries)
    write_json(cell_root / "run_manifest.json", manifest, immutable=False)
    return manifest


def main(argv=None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--source-root", type=Path, default=DEFAULT_ROOT)
    parser.add_argument("--output-root", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--eval-seed", type=int, required=True, choices=(43, 44))
    parser.add_argument("--repeat", type=int, required=True, choices=(1, 2, 3))
    parser.add_argument("--base-url", required=True)
    parser.add_argument("--workers", type=int, default=24)
    print(json.dumps(run_cell(**vars(parser.parse_args(argv))), indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
