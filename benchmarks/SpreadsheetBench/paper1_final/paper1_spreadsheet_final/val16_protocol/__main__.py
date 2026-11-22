"""CLI for the independent original-split non-full protocol."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from .dependency_audit import audit_independent_implementation
from .qualification import ARMS, freeze_qualification, run_qualification
from .s0 import freeze_nonfull
from .s1 import (
    freeze_no_skill,
    freeze_skillopt,
    freeze_trace2skill,
    import_skillopt_qualification,
    run_direct_synthesis,
    run_skillopt,
)


def _print(value) -> None:
    print(json.dumps(value, ensure_ascii=False, indent=2, sort_keys=True))


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("phase", choices=("audit", "S0", "S1", "S2", "S3"))
    parser.add_argument(
        "action",
        nargs="?",
        choices=(
            "freeze",
            "direct-synthesis",
            "no-skill",
            "trace2skill",
            "run-skillopt",
            "freeze-skillopt",
            "import-skillopt-qualification",
            "run",
        ),
    )
    parser.add_argument("--root", type=Path)
    parser.add_argument("--base-url", default="http://127.0.0.1:18042/v1")
    parser.add_argument("--workers", type=int, default=24)
    parser.add_argument("--arms", nargs="+", choices=ARMS, default=list(ARMS))
    parser.add_argument("--source-skill", type=Path)
    parser.add_argument("--source-manifest", type=Path)
    parser.add_argument(
        "--gpu-indices",
        default="0",
        help="comma-separated physical GPU indices frozen by S0",
    )
    args = parser.parse_args()
    if args.phase == "audit":
        _print(audit_independent_implementation())
        return 0
    if args.root is None:
        parser.error("--root is required")
    if args.phase == "S0" and args.action == "freeze":
        try:
            gpu_indices = tuple(int(value) for value in args.gpu_indices.split(","))
        except ValueError:
            parser.error("--gpu-indices must be comma-separated integers")
        _print(freeze_nonfull(args.root, gpu_indices=gpu_indices))
    elif args.phase == "S1" and args.action == "direct-synthesis":
        _print(run_direct_synthesis(args.root, base_url=args.base_url))
    elif args.phase == "S1" and args.action == "no-skill":
        _print(freeze_no_skill(args.root))
    elif args.phase == "S1" and args.action == "trace2skill":
        _print(freeze_trace2skill(args.root))
    elif args.phase == "S1" and args.action == "run-skillopt":
        run_skillopt(args.root, base_url=args.base_url, workers=args.workers)
    elif args.phase == "S1" and args.action == "freeze-skillopt":
        _print(freeze_skillopt(args.root))
    elif args.phase == "S1" and args.action == "import-skillopt-qualification":
        if args.source_skill is None or args.source_manifest is None:
            parser.error("qualification import requires --source-skill and --source-manifest")
        _print(
            import_skillopt_qualification(
                args.root,
                source_skill=args.source_skill,
                source_manifest=args.source_manifest,
            )
        )
    elif args.phase == "S2" and args.action == "run":
        _print(
            run_qualification(
                args.root,
                base_url=args.base_url,
                workers=args.workers,
                arms=tuple(args.arms),
            )
        )
    elif args.phase == "S3" and args.action == "freeze":
        _print(freeze_qualification(args.root))
    else:
        parser.error("invalid phase/action combination")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
