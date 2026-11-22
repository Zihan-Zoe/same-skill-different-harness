# AmazonSOP Aircraft v2 Collaborator Handoff

Code-only package: `amazon_sop_aircraft_v2_code_only_20260831.tar.gz`.

## Scope

This handoff contains only the verified AmazonSOP Aircraft v2 evaluation code.
It intentionally excludes datasets, model weights, frozen skills, external
repositories, API credentials, and experiment outputs. Obtain those artifacts
separately and verify their hashes before running. Use the Qwen-generated
frozen skills unchanged for cross-model evaluation; do not regenerate skills
with the target API model.

The protocol evaluates four fixed arms (`no_skill`, `direct_synthesis`,
`skillopt`, and `trace2skill`) under H0--H4. H0--H3 form the primary ladder;
H4 is an oracle diagnostic. S9 is a separate H2-only bundled-budget diagnostic.

## Required external artifacts

Place or remap these dependencies before creating a new S0 freeze:

- Split root: `data/amazon_sop_aircraft_train30_methodval10_harnessval10_test50/`
  with `train`, `method_val`, `harness_val`, `test`, and `audit_reserve`.
- Official Amazon SOP-Bench checkout containing
  `aircraft_inspection/sop.txt` and `aircraft_inspection/toolspecs.json`.
- The three Qwen-generated frozen `final_skill.md` files referenced by
  `ARM_PATHS` in `protocol.py`.
- For local Qwen provenance, the exact model `config.json`. For another model,
  copy the included provenance template, fill in the immutable model/API
  version, and point `PAPER1_MODEL_PROVENANCE` to it. Do not put credentials in
  this file:

```bash
cp AmazonSOPBench/paper1_final/paper1_aircraft_final_v2/model_provenance.example.json \
  model_provenance.json
# Edit model_provenance.json, then keep this variable set for the whole run.
export PAPER1_MODEL_PROVENANCE="$PWD/model_provenance.json"
```

`protocol.py` resolves the benchmark artifacts relative to the repository and
hashes the selected model-provenance file. Adapt artifact paths only in a new
copy; never overwrite or reinterpret a previously frozen S0 run.

## Environment

Python 3.10 is recommended. From the unpacked archive:

```bash
uv venv .venv --python python3.10
uv pip install --python .venv/bin/python -r requirements-amazon-v2.txt
```

The model endpoint must implement OpenAI-compatible chat completions. Set
`OPENAI_API_KEY`; local vLLM may use `EMPTY`. Each assistant turn must be text
containing exactly one `<tool_call>...</tool_call>` or one
`<final_response>...</final_response>`. Provider-native tool calls are rejected
by this frozen protocol. A bridge must preserve text and usage metadata without
simulating observations.

The archive includes `provider_bridge/bedrock_bridge.py` for Sonnet on AWS
Bedrock. It does not include AWS credentials. Start it after configuring the
collaborator's own credentials and exact model permission:

```bash
export PAPER1_MODEL_ID=us.anthropic.claude-sonnet-4-6
export AWS_REGION=us-west-2
.venv/bin/python provider_bridge/bedrock_bridge.py \
  --port 9200 --audit outputs/amazon_v2/provider_audit.jsonl
```

## API adaptation and freeze

Use a new output root for every model/API version. `qwen_vllm` sends seed,
top-p, and `enable_thinking=false`; `bedrock_sonnet_bridge` omits unsupported
seed/top-p/thinking fields. Add another runtime profile only when required by a
provider, record the exact model/API version, and rerun S0--S3. Do not tune the
harness based on VAL performance.

```bash
ROOT=/absolute/path/to/new_model_amazon_v2

uv run python -m AmazonSOPBench.paper1_final.paper1_aircraft_final_v2 \
  S0 --root "$ROOT" --profile bedrock_sonnet_bridge \
  --model provider-model-version
uv run python -m AmazonSOPBench.paper1_final.paper1_aircraft_final_v2 \
  S1 --root "$ROOT"
```

S1 imports and hash-freezes the existing Qwen skills. Then run every arm on
VAL10, freeze S3, run TEST50 repeats 1--3, and finalize:

```bash
for arm in no_skill direct_synthesis skillopt trace2skill; do
  uv run python -m AmazonSOPBench.paper1_final.paper1_aircraft_final_v2 \
    S2 --root "$ROOT" --arm "$arm" --endpoint "$OPENAI_BASE_URL" --workers 10
done
uv run python -m AmazonSOPBench.paper1_final.paper1_aircraft_final_v2 S3 --root "$ROOT"

for repeat in 1 2 3; do
  for arm in no_skill direct_synthesis skillopt trace2skill; do
    uv run python -m AmazonSOPBench.paper1_final.paper1_aircraft_final_v2 \
      S4 --root "$ROOT" --arm "$arm" --repeat "$repeat" \
      --endpoint "$OPENAI_BASE_URL" --workers 10
  done
done
uv run python -m AmazonSOPBench.paper1_final.paper1_aircraft_final_v2 \
  S4-finalize --root "$ROOT"
```

This produces 200 VAL10 executions and 3,000 locked-test executions. S3 is an
interface/code qualification gate, not a performance gate.

For a complete API run, the included resume-safe pipeline executes the same
order and then runs S9 by default:

```bash
export AMAZON_V2_ROOT="$PWD/outputs/cross_model/sonnet/amazon_sop_aircraft_v2"
export AMAZON_V2_ENDPOINT=http://127.0.0.1:9200/v1
export AMAZON_V2_PROFILE=bedrock_sonnet_bridge
export AMAZON_V2_MODEL=us.anthropic.claude-sonnet-4-6
export AMAZON_V2_WORKERS=4
bash scripts/run_amazon_aircraft_v2_api.sh
```

Set `AMAZON_V2_RUN_S9=0` only when intentionally running primary S4 without the
separate budget diagnostic. Existing immutable task artifacts are reused, so
the pipeline can be restarted with the same root after an interruption.

## S9 diagnostic

S9 keeps H2 fixed and jointly varies maximum output tokens, turns, and the
per-task wall-clock cap:

| Budget | Tokens | Turns | Task timeout |
|---|---:|---:|---:|
| Low | 4096 | 3 | 120 s |
| Medium | 16384 | 30 | 360 s |
| High | 32768 | 60 | 720 s |

Run all 12 `VAL10 × budget × arm` cells once, invoke `s9 freeze`, then run all
36 `TEST50 × budget × arm × repeat` cells and invoke `s9 finalize-test`. This is
120 qualification plus 1,800 test executions. The three caps are a bundled
condition; do not claim an individually causal token, turn, or time effect.
High requires a context length large enough for the input plus 32,768 output
tokens; the verified local launcher uses 65,536.

## Required audits

Accept a run only when all of the following hold:

- `S4/finalize_manifest.json` has status `finalized` and 3,000 executions.
- `S9/qualification_freeze.json` has status
  `qualified_code_and_interface_only` and 120 executions.
- `S9/TEST50_repeat3_diagnostic_freeze.json` has status
  `complete_and_frozen`, 1,800 executions, and zero infrastructure errors.
- Every summary has its expected task count and zero infrastructure errors.
- Budget exhaustion is retained as an experimental outcome, not rewritten as
  infrastructure failure.
- No v1 output, data, generated skill, or test observation is mixed into v2.

Task-level `result.json` files retain raw turns, real tool observations,
protocol rejections, usage, scores, and telemetry for later behavior analysis.

## Verified reference run

The local Qwen3.5-9B reference run completed on 2026-08-31 using evaluation
seed 42 and three identical repeats. S4 finalized 3,000/3,000 executions. S9
qualified 120/120 VAL10 executions and finalized 1,800/1,800 TEST50 executions
across 36 cells. All 48 S9 summaries had their expected task counts and zero
infrastructure errors. Seventeen TEST50 task deadlines were reached and retained
as budget-exhaustion outcomes under the frozen policy; they are not
infrastructure failures. After finalization, all eight local vLLM processes,
tmux sessions, and ports were confirmed stopped.

The verified outputs are deliberately not included in the code-only archive.

## Package integrity

After extraction, run:

```bash
sha256sum -c CODE_MANIFEST.sha256
.venv/bin/python -m pytest -q tests/test_amazon_sop_aircraft_v2_protocol.py
```

The test import requires the split, official SOP checkout, and frozen skills to
have been placed at the paths above. The package manifest records the source
commit and every included file hash. The archive contains no data, skills,
results, model weights, virtual environments, external repositories, or keys.
