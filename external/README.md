# Third-party code

| Directory | Upstream | License | Use in this study |
|---|---|---|---|
| `SkillOpt/` | SkillOpt (Microsoft) | MIT (`LICENSE`) | SkillOpt skill construction |
| `Trace2Skill/` | Trace2Skill | Apache-2.0 (stated in its README; `LICENSE` added here) | Trace2Skill skill construction |
| `AgentRx/` | AgentRx (Microsoft), commit `7a18c797` | MIT (`LICENSE.txt`) | Reference for the constraint-grounded root-cause labeling |
| `simple-evals/` | OpenAI simple-evals | MIT (`LICENSE`) | SimpleQA grader |
| `bigcodebench/` | BigCodeBench | Apache-2.0 (`LICENSE`) | BigCodeBench-Hard evaluator |
| `SOP-Bench/` | Amazon SOP-Bench | CC-BY-NC-4.0 (`LICENSE`) | Amazon SOP tasks and tools; non-commercial use only |

**Not redistributed** (obtain from upstream):

- The Anthropic `xlsx` skill bundle shipped with Trace2Skill (`spreadsheet_agent/skills/xlsx*`, `released_skills/`), which is "© Anthropic, PBC. All rights reserved." Our SpreadsheetBench Trace2Skill artifact was evolved from this bundle, so only its hash is given in `skills/frozen/README.md`.
- The UCSB SOPBench runtime (`https://github.com/Leezekun/SOPBench`, commit `b30bb29c343835325463a4e1653d113170110018`), which has no license file.
- The official SQuAD v1.1 evaluation script (`evaluate-v1.1.py`, from `https://rajpurkar.github.io/SQuAD-explorer/`), which has no license file.
