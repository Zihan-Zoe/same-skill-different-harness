# E01 action semantics — qwen-main-dev-v1

This first development version contains eight actions: H1/H2 crossed with
NoSkill, Direct synthesis, SkillOpt, and Trace2Skill, all on Qwen3.5-9B.
The arm identifiers in protocol.json are the authoritative implementation names.

Each action means a complete **restart using the historical S4 configuration**
for that benchmark. These records do not represent continuing from a shared
checkpoint. No H0, H3, H4, model switch, or S9 budget action enters this version.
H1/H2 retain their benchmark-specific interface/recovery semantics, frozen skill
artifacts and native scorer; labels do not imply identical tools across benchmarks.

The baseline action is selected on router-training tasks by macro quality; it
is not assumed to be cheapest. At k=0 an actual execution must take place:
there is no free STOP. Future single-probe routing must separately define
keep_current, restart and continuation and charge the probe. None is fabricated
from independent S4 rollouts here.

`Default` is a historical label, **not** S9 Medium. Saved effective fields appear
in each manifest record. Original S0/protocol metadata is copied to the local
source_metadata.json; absent fields remain unknown. This phase launches no
evaluation and does not inherit current YAML settings into historical runs.

Before adding budget/model actions, create a new protocol version and artifact
directory. Require matching task coverage and audit model revision, skill bytes,
tool permissions, native budget, grader, token accounting and failure semantics.
Do not expand the candidate set after looking at the protected test partition.

Limitations carried forward from the coverage audit: Amazon versions cannot be
silently mixed across models; BigCode historical v1 is not current v2; historical
Spreadsheet code provenance differs across model packages. This Qwen-only version
does not resolve or bypass these cross-model differences.
