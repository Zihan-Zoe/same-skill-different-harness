# Paper 1 Claude/OpenAI API Run Pipeline

This guide is for the collaborator adapting the frozen Paper 1 evaluation to Claude API and OpenAI API models. The target model must evaluate the supplied Qwen-generated skills exactly as transferred. Do not regenerate, edit, select, summarize, or translate a skill.

## 1. Unpack and verify

```bash
tar -xzf paper1_cross_model_bundle_20260818.tar.gz
cd paper1_cross_model_bundle_20260818
sha256sum -c CODE_MANIFEST.sha256
uv venv .venv --python python3.10
uv sync --frozen
```

Read `HANDOFF.md`, then check `BUNDLE_INVENTORY.txt`. Do not proceed if any checksum fails. Install benchmark system dependencies listed in `requirements-system.md`; SpreadsheetBench requires LibreOffice headless.

## 2. Configure one provider at a time

Copy the appropriate template without committing the result:

```bash
cp configs/openai.env.example .env.openai
cp configs/claude.env.example .env.claude
```

Set the API key, exact model/snapshot ID, base URL where applicable, concurrency, and provider timeout. The key must remain in an environment variable. Keep the frozen temperature, top-p, token/turn budgets, harness prompts, tool schemas, recovery/reflection policy, evaluator, data, and skill bytes unchanged.

The adapters must record both requested and effective values. If the API does not accept `seed=42`, omit the unsupported request field and record:

```json
{"eval_seed_label": 42, "seed_supported": false}
```

“ChatGPT API” in this handoff means an OpenAI API model endpoint, not the ChatGPT web application.

## 3. Validate the adapter

For each provider/model and benchmark:

1. Confirm the model ID returned by the provider.
2. Run one NoSkill and one SkillOpt smoke item.
3. Confirm raw response, parsed answer, evaluator output, usage, latency, attempts, tool events, errors, and hashes are saved.
4. Confirm background telemetry is not inserted into model-visible messages.
5. Confirm the same complete frozen package is injected for every task in a skill arm; no retrieval/router is allowed.

Provider adaptation may translate message and tool-call schemas, but it must not change the causal harness treatment.

## 4. Run S2 qualification

Run all four arms on the frozen harness-validation split:

```text
NoSkill, Direct-Synthesis, SkillOpt, Trace2Skill
× H0, H1, H2, H3, H4
× repeat 1
```

Use the benchmark launcher under `code/<benchmark>/`. Invoke its `S2`/qualification command with the selected provider config and an empty output root. Exact launcher examples are listed in `configs/benchmark_commands.md` because benchmark CLIs differ.

S2 is an integrity gate, not a performance gate. It passes only when the expected matrix is complete, infrastructure errors are zero, evaluator/tool execution works, and all data/skill hashes match. Do not tune prompts or provider settings based on validation accuracy.

## 5. Freeze S3

Run the benchmark finalize/freeze command. S3 must record:

- provider and exact model ID;
- adapter/code/dependency hashes;
- requested and effective generation parameters;
- skill, split, evaluator, tool-schema, and local-index hashes;
- S2 expected/observed counts and error audit.

Do not open the locked test until S3 succeeds. Keep Claude and OpenAI freezes separate.

## 6. Run S4

For every benchmark, provider, and model, run:

```text
4 arms × H0–H4 × repeats 1–3 × locked test
generation_seed = 42 for every supplied skill
eval_seed_label = 42
```

An arm/repeat may run independently, but every task in a condition must use the same frozen configuration. Use atomic writes, one lock and log per cell, and resume only missing or infrastructure-failed items. Model/execution/evaluator failures are results, not automatic rerun targets.

## 7. Run S9 diagnostics

Run S9 only for SpreadsheetBench, LiveMathematicianBench, and UCSB SOPBench. Fix H2 and run all four arms under:

| Budget | Max tokens | Max turns | Timeout |
|---|---:|---:|---:|
| Low | 4,096 | 3 | 120 s |
| Medium | 16,384 | 30 | 360 s |
| High | 32,768 | 60 | 720 s |

Use repeats 1–3. S9 is diagnostic and must remain separate from the S4 estimate. If a provider enforces a lower cap, preserve the requested budget, record the effective cap, and report a provider capability constraint.

## 8. Benchmark-specific checks

- **SpreadsheetBench:** recalculate every produced workbook with LibreOffice before evaluation; use an isolated `UserInstallation` per worker and save recalculation telemetry.
- **LiveMath:** keep post-hoc meta/non-meta IDs outside the model-visible data path.
- **UCSB/Amazon SOP:** reset runtime state for every attempt; tool telemetry is background-only.
- **HotpotQA Context:** provided context must be byte-identical across arms/harnesses.
- **HotpotQA FullWiki:** use only the supplied frozen local Wikipedia index; never substitute live web search.
- **BigCodeBench-Hard:** run the pinned local evaluator in isolation and never reveal private tests.
- **SimpleQA:** use the frozen grader contract and a separate grader endpoint; the target model must not grade itself.
- **SQuAD 1.1:** use deterministic benchmark-native EM/F1 and identical context across conditions.

## 9. Finalize and return

Finalize fail-closed against each benchmark’s expected matrix. Return:

```text
S2/ and S3/ freezes
S4/ item artifacts and summaries
S9/ artifacts where applicable
resolved configs
provider/model metadata
runner and proxy logs
final audit report
CODE_MANIFEST.sha256
```

Do not return API keys or authorization headers. Preserve quarantined originals and explicit lineage for any infrastructure-only repair.
