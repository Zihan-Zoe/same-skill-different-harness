# SimpleQA Paper 1 S2–S3

This implementation qualifies the common H0–H4 harness on the frozen
`harness_val15` partition only. It never reads `test300` during S2/S3.

Four frozen arms are expected: NoSkill, Direct-Synthesis, SkillOpt, and
Trace2Skill. H0–H3 are primary mechanisms; H4 is gold-derived diagnostic only.
The target model never receives the reference answer except indirectly through
the one-time redacted H4 grader category. The exact official SimpleQA grader
template is loaded from the pinned `external/simple-evals/simpleqa_eval.py`.

Each task artifact records answer messages, target usage, grader responses,
grader usage, recovery/reflection events, and the final three-way grade.
