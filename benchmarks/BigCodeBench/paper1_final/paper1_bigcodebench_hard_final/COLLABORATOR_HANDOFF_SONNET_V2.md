# Sonnet BigCodeBench-Hard v2 Handoff

Package version: `sonnet-bigcode-v2-20260831`.

## What This Package Fixes

The previous Sonnet BigCode run used an evaluator environment that was missing
multiple public task dependencies. Missing imports were returned as ordinary
test failures, so model performance was understated and H2--H4 recovery paths
were changed. This v2 package is a complete replacement, not a patch set.

V2 adds a fail-closed S0 dependency probe, qualification of all 15
harness-validation tasks, four-arm S1/S3 freezes, three S4 repeats, a finalizer,
portable environment setup, the frozen split and skills, the pinned official
evaluator source, and the audited Sonnet Bedrock bridge.

## Included and Excluded

Included: runnable protocol code, setup/run scripts, frozen train70 /
method-val20 / harness-val15 / test43 split, three Qwen-generated fixed skills,
official evaluator source at the frozen revision, dependency pins, tests, and
package checksums.

Excluded: model weights, virtual environments, credentials, historical Qwen or
invalid Sonnet results, caches, and unrelated benchmarks. Environment creation
requires access to PyPI. Sonnet access requires collaborator-provided AWS
credentials and Bedrock model permission.

## Verify and Set Up

From the extracted package root:

```bash
sha256sum -c CODE_MANIFEST.sha256
bash scripts/setup_bigcode_sonnet_v2.sh
```

The evaluator requires Linux, Python 3.10, `uv`, and `bubblewrap` (`bwrap`). Do
not replace `.bigcode-eval` with a partial general-purpose environment. S0 will
block if the environment cannot execute the frozen protocol faithfully.

## Start Sonnet

The bridge accepts standard AWS credentials or the existing `ada` refresh flow.
Never place secrets in this repository or in the archive.

```bash
export PAPER1_MODEL_ID=us.anthropic.claude-sonnet-4-6
export AWS_REGION=us-west-2
.venv-sonnet-bigcode-v2/bin/python \
  BigCodeBench/paper1_final/paper1_bigcodebench_hard_final/bedrock_bridge.py \
  --port 9200 --audit outputs/sonnet_bigcode_v2_eval42/provider_audit.jsonl
```

For `ada`, also export `SHIM_ADA_ACCOUNT` and optionally `SHIM_ADA_ROLE`. The
bridge records requested/effective parameters, provider request IDs, token use,
latency, retries, rate limits, and the fact that Bedrock Converse does not expose
the requested evaluation seed.

## Run the Complete Pipeline

In another terminal:

```bash
export PAPER1_ENDPOINT=http://127.0.0.1:9200/v1
export PAPER1_MODEL_ALIAS=us.anthropic.claude-sonnet-4-6
export PAPER1_WORKERS=4
bash scripts/run_bigcode_sonnet_v2.sh
```

The script is resumable because each immutable task result is reused. Its order
is S0 -> S1 -> four-arm S2 -> S3 -> four arms x three S4 repeats -> S4 finalize.
It runs 300 validation executions and 2,580 locked-test executions. Increase
workers only after API quota and evaluator CPU/memory behavior are qualified.

To use another OpenAI-compatible Sonnet endpoint, skip the included bridge and
set `PAPER1_ENDPOINT` and `PAPER1_MODEL_ALIAS` appropriately.

## Leakage and Failure Policy

Do not open or place `evaluator_private.json` in any model prompt. The protocol
loads it only inside evaluator orchestration. S0 executes canonical solutions
only on harness-validation; it reads only public `libs` metadata for locked
test dependency coverage. Any missing import, evaluator drift, infrastructure
error, incomplete arm, or missing repeat blocks the next freeze/finalizer.

## Outputs

Default root: `outputs/sonnet_bigcode_v2_eval42/`.

- `S0/freeze_manifest.json`: split hashes, effective model alias, evaluator
  revision, dependency imports, and qualification of all 15 validation tasks.
- `S1/freeze_manifest.json`: hashes of NoSkill and all three fixed skills.
- `S2/.../result.json`: validation conversations, attempts, code, evaluator
  details, usage, and telemetry; `S2/summaries/` contains arm summaries.
- `S3/qualification_freeze.json`: four-arm, 20-cell qualification freeze.
- `S4/test/H*/repeat_R/ARM/TASK/result.json`: complete locked-test records.
- `S4/summaries/repeat_R/ARM.json` and `S4/final_manifest.json`: fail-closed
  aggregation and checksums.
- provider audit JSONL: API request metadata; no authorization headers.

Retain the package manifest, S0/S1/S3/S4 manifests, provider audit, runner logs,
and all task-level result JSON for reproducibility and behavior analysis.

The frozen official suite contains one harness-validation task (`590`) and two
locked-test tasks (`101`, `1040`) whose tests require live network access. The
network-disabled policy is intentional. S0 requires task 590 to exhibit exactly
the expected DNS-blocked signature while the other 14 canonical solutions pass;
the two locked tasks must be reported in an exclusion sensitivity analysis.
