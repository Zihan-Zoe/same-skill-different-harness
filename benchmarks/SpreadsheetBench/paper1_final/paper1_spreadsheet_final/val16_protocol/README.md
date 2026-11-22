# Clean SkillOpt-Split Protocol

This folder independently implements the non-full Paper 1 protocol. It does
not import or read any historical `paper1_three_method_*` implementation,
qualification result, or output root. The only method dependencies are pinned
external SkillOpt and the released Trace2Skill 35B unified package.

The authoritative source is
`SkillBench/datasets/spreadsheetbench/split_manifest.json`; generated
Trace2Skill-original split directories are not inputs to this protocol.

## Data roles

- train80: native SkillOpt `train` split for updates.
- method-val24: native `native_selection_val`, `h3_guard_val`, and
  `unused_val_reserve`; combined with train80 for the one-call
  Direct-Synthesis catalog.
- harness-val16: native `common_eval_val`, used only for disjoint H0-H4
  code/interface qualification.
- test280: native locked test split, not materialized into the non-full run.

The released Trace2Skill package may be used in VAL16 interface qualification,
but not in the SkillOpt-split primary S4: upstream does not provide task-level
generation IDs, so overlap with the locked test280 cannot be excluded.

## Harnesses

- H0: fixed package direct injection and one generation turn.
- H1: H0 through a standardized fixed-package interface.
- H2: H1 plus execution tracking, runtime-error feedback, and recovery.
- H3: branch from H2 plus one outcome-blind revision; failed revisions fall
  back to the executable H2 program.
- H4: branch from H2 plus one evaluator mismatch-location revision. Expected
  values are withheld; H4 is diagnostic only.

Every task receives the same complete frozen package. Trace2Skill's
`SKILL.md + recalc.py` package is serialized as a whole; retrieval is disabled.

## Formula recalculation

Generated workbooks from every arm and H0-H4 pass through the same clean
runtime adapter before evaluator access. If an evaluator-scored cell contains
a formula, the adapter opens a temporary copy with LibreOffice UNO, runs
`calculateAll()`, stores it, verifies that every scored formula has a cached
value, and atomically replaces the prediction. Each invocation uses a unique
`UserInstallation` profile, removes inherited `LD_LIBRARY_PATH`, and records
formula/cache counts, hashes, timing, and process status.

The released Trace2Skill `recalc.py` is preserved byte-for-byte as part of the
native package, but its self-reported status is not accepted as evidence: on
this host it can return success without populating formula caches. Runtime
recalculation is therefore a benchmark service shared by all methods, not a
Trace2Skill-only intervention.

Native SkillOpt is launched through `skillopt_entry.py`. The external checkout
is not edited: the entry point replaces its evaluator references at runtime so
the same verified recalculation runs before native rollout scoring. Each
prediction receives an adjacent `*_pred.recalculation.json`; SkillOpt package
freeze fails if any prediction lacks successful telemetry or retains a missing
formula cache.

SkillOpt S1 uses one Qwen endpoint on GPU0 with `max_num_seqs=24` and 24
client workers. Its outer per-task deadline is 1800 seconds; the native worker
receives a 1440-second internal deadline, reserving 360 seconds to finish code
execution, recalculation, telemetry writes, and thread shutdown. Package freeze
rejects any synthetic `task-timeout-*` result. The proxy upstream timeout is
630 seconds, below the 660-second Qwen client timeout, so abandoned requests do
not remain attached to the proxy.

## Run

After confirming no unrelated GPU work is active:

```bash
RUN_ROOT=outputs/paper1_skillopt_split_clean/nonfull_seed42 \
  bash SkillBench/paper1_original_split_clean/serve_qwen8.sh serve

RUN_ROOT=outputs/paper1_skillopt_split_clean/nonfull_seed42 \
  bash SkillBench/paper1_original_split_clean/run_nonfull.sh
```

Frozen arms are managed together under `RUN_ROOT/frozen_packages/`:
`no_skill`, `direct_synthesis`, `trace2skill_35b`, and `skillopt`.

For code/interface qualification only, an existing native-init SkillOpt skill
may be imported after its train80, selection-val8, seed, test-lock, and VAL16
eligibility hashes pass the fail-closed lineage audit. Run only that arm with
`S2 run --arms skillopt`; its 80 task artifacts are reused if the complete
four-arm qualification is run later. This import never replaces formal
blank-init S1.

Do not implement or run the full protocol until
`RUN_ROOT/S3/qualification_freeze.json` exists.
