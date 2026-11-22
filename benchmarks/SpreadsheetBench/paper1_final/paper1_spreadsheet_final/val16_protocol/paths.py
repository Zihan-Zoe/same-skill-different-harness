"""Only approved source and data paths for the clean protocol."""

from pathlib import Path

PACKAGE = Path(__file__).resolve().parent
# val16_protocol is vendored under
# SpreadsheetBench/paper1_final/paper1_spreadsheet_final/.
REPOSITORY = PACKAGE.parents[3]
DATASET_ROOT = REPOSITORY / "data/spreadsheetbench_verified_400"
DATASET = DATASET_ROOT / "dataset.json"
SKILLOPT_SPLIT_ROOT = REPOSITORY / "SkillBench/datasets/spreadsheetbench"
SKILLOPT_SPLIT_MANIFEST = SKILLOPT_SPLIT_ROOT / "split_manifest.json"
EXTERNAL_SKILLOPT = REPOSITORY / "external/skill_evolution_methods/SkillOpt"
EXTERNAL_TRACE2SKILL = REPOSITORY / "external/skill_evolution_methods/Trace2Skill"
TRACE2SKILL_RELEASED = EXTERNAL_TRACE2SKILL / "released_skills/trace2skill-xlsx-35B-combined"
PROTOCOL = PACKAGE / "protocol_nonfull.json"
BLANK_SKILL = PACKAGE / "assets/blank_skill.md"
