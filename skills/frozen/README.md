# Frozen skills

`<benchmark>/<method>/final_skill.md` is the exact skill text injected for that benchmark and skill condition. NoSkill injects no skill. All artifacts were built by Qwen3.5-9B with seed 42 from the training split (SkillOpt and Trace2Skill also use the method-validation split for selection) and frozen before any test evaluation. The same bytes are used for every target model.

For Trace2Skill, the evolved candidate is kept only if it beats its human-written initial skill on method validation; on UCSB SOP, Amazon SOP, HotpotQA, SimpleQA, and SQuAD it did not, so the frozen artifact there is the human-written initial skill. HotpotQA Context and FullWiki share the same skills.

The SpreadsheetBench Trace2Skill artifact is not redistributed because it derives from an Anthropic-licensed seed bundle (see `external/README.md`); its SHA-256 is `4e148efd4a125e9c4caf88340ceeb76da5c7299d8e717208ba960712931b8f2a`.

Verify: `cd skills/frozen && sha256sum -c SHA256SUMS`.
