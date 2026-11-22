# Controlled root induction

This directory implements the source-side manipulation-check pilot defined in
`iclr_paper/eval/20260922/cross_benchmark_root_invariance_feasibility/controlled_root_induction_protocol.md`.

The first frozen pilot induces the same one-shot, non-committing transient
`Execution/tool` error in Amazon SOP, Hotpot FullWiki, and UCSB SOP. Every task
is crossed with two unperturbed A/A runs, a generic retry control, and targeted
actionable H2 feedback. It uses 15 source-side tasks per benchmark and does not
open locked TEST.

Dry-run and save the resolved configuration:

```bash
uv run --no-sync python -m paper1_final_implenment.root_cause.controlled_root_induction.runner \
  --endpoints http://localhost:8000/v1 --dry-run
```

Run, then analyze:

```bash
uv run --no-sync python -m paper1_final_implenment.root_cause.controlled_root_induction.runner \
  --endpoints http://localhost:8000/v1 http://localhost:8001/v1 http://localhost:8002/v1 \
  --workers 18
uv run --no-sync python -m paper1_final_implenment.root_cause.controlled_root_induction.analyze
uv run --no-sync python -m paper1_final_implenment.root_cause.controlled_root_induction.postprocess
```

The full confirmatory experiment remains gated on at least two induced roots
and at least 50 eligible tasks per `benchmark × root` cell.
