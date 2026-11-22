#!/usr/bin/env python3
"""Register a Paper 1 native adapter and invoke upstream SkillOpt."""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
UPSTREAM = ROOT / "external/skill_evolution_methods/SkillOpt"
sys.path[:0] = [str(UPSTREAM), str(ROOT)]

from integrations.paper1_native_methods import (AmazonAircraftSkillOptAdapter, BigCodeBenchHardSkillOptAdapter,
                                                HotpotFullWikiSkillOptAdapter, OfficeQASkillOptAdapter, SimpleQASkillOptAdapter,
                                                SquadV11SkillOptAdapter)
from scripts import train as upstream_train  # type: ignore


def main() -> None:
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--paper1-benchmark", choices=("amazon_aircraft", "hotpot_fullwiki", "bigcodebench_hard", "simpleqa", "squad_v1_1", "officeqa_paper1"), required=True)
    known, rest = parser.parse_known_args()
    registry = {"amazon_aircraft": AmazonAircraftSkillOptAdapter,
                "hotpot_fullwiki": HotpotFullWikiSkillOptAdapter,
                "bigcodebench_hard": BigCodeBenchHardSkillOptAdapter,
                "simpleqa": SimpleQASkillOptAdapter,
                "squad_v1_1": SquadV11SkillOptAdapter,
                "officeqa_paper1": OfficeQASkillOptAdapter}
    upstream_train._ENV_REGISTRY[known.paper1_benchmark] = registry[known.paper1_benchmark]
    sys.argv = [sys.argv[0], *rest]
    upstream_train.main()


if __name__ == "__main__": main()
