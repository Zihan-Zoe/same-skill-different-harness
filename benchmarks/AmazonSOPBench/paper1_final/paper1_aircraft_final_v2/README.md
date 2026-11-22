# Amazon SOP Aircraft v2

This is an independent, fail-closed replacement for the v1 aircraft-inspection evaluator. It reuses the frozen split and four Qwen-generated skill packages but never reads or merges v1 results.

## Why v2 exists

The v1 parser selected the last tagged action and preferred a final response. A model could therefore emit tool calls, simulated observations, and a final response in one assistant message without any runner-executed tool call. This affected both the Qwen and Sonnet evaluations.

v2 requires every assistant turn to full-match exactly one textual action:

```text
<tool_call>{"name":"ToolName","arguments":{...}}</tool_call>
```

or:

```text
<final_response>{...the seven public fields...}</final_response>
```

The runner rejects mixed/multiple actions, surrounding prose, malformed JSON, unknown tools, invalid argument schemas, native tool calls, and any final response submitted before all seven real runner observations have been collected. H0/H1 stop on interface errors; H2–H4 expose bounded error feedback and recovery. Raw rejected output is retained for telemetry but is never copied back into model-visible history.

## Qualification and execution

Freeze Qwen runtime and import the existing S1 skills:

```bash
cd .
uv run --no-sync python -m AmazonSOPBench.paper1_final.paper1_aircraft_final_v2 S0
uv run --no-sync python -m AmazonSOPBench.paper1_final.paper1_aircraft_final_v2 S1
```

Run all four VAL10 arms against an OpenAI-compatible endpoint, then freeze S3. S3 requires real H2 tool execution for every arm and at least one accepted strict final across the matrix; an individual frozen skill's invalid final remains a scored method failure rather than a performance gate:

```bash
for arm in no_skill direct_synthesis skillopt trace2skill; do
  uv run --no-sync python -m AmazonSOPBench.paper1_final.paper1_aircraft_final_v2 \
    S2 --arm "$arm" --endpoint http://127.0.0.1:8000/v1 --workers 10
done
uv run --no-sync python -m AmazonSOPBench.paper1_final.paper1_aircraft_final_v2 S3
```

Only after S3 passes, run each arm and repeat on TEST50 and finalize:

```bash
for repeat in 1 2 3; do
  for arm in no_skill direct_synthesis skillopt trace2skill; do
    uv run --no-sync python -m AmazonSOPBench.paper1_final.paper1_aircraft_final_v2 \
      S4 --arm "$arm" --repeat "$repeat" --endpoint http://127.0.0.1:8000/v1 --workers 10
  done
done
uv run --no-sync python -m AmazonSOPBench.paper1_final.paper1_aircraft_final_v2 S4-finalize
```

For Sonnet, use a separate root, the `bedrock_sonnet_bridge` profile, and the bridge model name during S0. Do not copy Qwen S0/S2/S3 artifacts or mix either model with v1 outputs.

```bash
ROOT=outputs/cross_model/sonnet/amazon_sop_aircraft_strict_actions_v2
uv run --no-sync python -m AmazonSOPBench.paper1_final.paper1_aircraft_final_v2 \
  S0 --root "$ROOT" --profile bedrock_sonnet_bridge --model us.anthropic.claude-sonnet-4-6
```

No API calls are made by S0, S1, S3, or `S4-finalize`. Model qualification begins at S2.

## S9 budget diagnostic

S9 is separate from primary S4 and fixes the strict-action harness at H2. It
jointly changes the token, turn, and per-task wall-clock caps, so Low/Medium/High are
bundled budget conditions rather than estimates of an individually causal
resource. The frozen settings are:

| Budget | Max tokens | Max turns | Timeout |
|---|---:|---:|---:|
| Low | 4096 | 3 | 120 s |
| Medium | 16384 | 30 | 360 s |
| High | 32768 | 60 | 720 s |

First qualify all four arms on VAL10 with one repeat, then freeze the interface
and run TEST50 with three repeats:

```bash
uv run --no-sync python -m AmazonSOPBench.paper1_final.paper1_aircraft_final_v2.s9 \
  run --split VAL10 --budget Low --arm no_skill --repeat 1 \
  --endpoint http://127.0.0.1:8200/v1 --workers 24
uv run --no-sync python -m AmazonSOPBench.paper1_final.paper1_aircraft_final_v2.s9 freeze

uv run --no-sync python -m AmazonSOPBench.paper1_final.paper1_aircraft_final_v2.s9 \
  run --split TEST50 --budget Low --arm no_skill --repeat 1 \
  --endpoint http://127.0.0.1:8200/v1 --workers 24
uv run --no-sync python -m AmazonSOPBench.paper1_final.paper1_aircraft_final_v2.s9 finalize-test
```

The complete diagnostic is 120 VAL10 executions followed by 1,800 TEST50
executions. High budget requires the separate 65,536-context vLLM runtime in
`scripts/start_amazon_aircraft_v2_s9_8gpu.sh`; do not serve S9 High with the
32,768-context S4 endpoints. The resume-safe schedulers are:

```bash
bash scripts/start_amazon_aircraft_v2_s9_8gpu.sh start
uv run --no-sync python scripts/run_amazon_aircraft_v2_s9_8gpu.py
```
