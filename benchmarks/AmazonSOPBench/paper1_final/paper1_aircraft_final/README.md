# Amazon SOP-Bench Aircraft Inspection

This package implements the Paper 1 H0–H4 common harness over the official
`amazon/sop-bench` `aircraft_inspection` configuration. The project-defined,
seed-42 split contains train30, method-val10, harness-val10, locked-test50,
and an unused audit reserve of 12 tasks.

Only `inputs` are rendered to the model. The seven expected output fields stay
evaluator-only. Every arm supplies one fixed domain package to every task; no
retrieval or routing occurs. H3 and H4 independently branch from H2. H4 is
diagnostic only. Tool calls, errors, cost, and trajectories are backend-only
telemetry.

```bash
uv run --no-sync python -m AmazonSOPBench.paper1_final.paper1_aircraft_final S0
uv run --no-sync python -m AmazonSOPBench.paper1_final.paper1_aircraft_final S1
uv run --no-sync python -m AmazonSOPBench.paper1_final.paper1_aircraft_final S2 \
  --arm no_skill --endpoint http://127.0.0.1:8000/v1 --workers 10
uv run --no-sync python -m AmazonSOPBench.paper1_final.paper1_aircraft_final S3
```
