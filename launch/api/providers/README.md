# Provider Bridge Contract

The frozen benchmark runners call a localhost OpenAI-compatible `/v1/chat/completions` endpoint. Implement one bridge process per provider:

- `providers/openai/`: forward to the selected OpenAI API model.
- `providers/claude/`: translate to/from Anthropic Messages API.

The bridge may translate roles, content blocks, finish reasons, usage fields, and tool-call JSON. It must map the frozen local model alias to the exact `PAPER1_MODEL_ID` and ignore no messages. Preserve message order, text bytes, tool names, JSON arguments, and tool observations. Never summarize history or skill text. Do not add a provider-specific system prompt.

Expose `/v1/models` and `/v1/chat/completions`. Save a sidecar request audit containing target model ID, requested/effective parameters, provider request ID, latency, token usage, seed support, retry count, and rate-limit events. Redact authorization headers and keys.

Transport retries are allowed only before a provider response is obtained. Benchmark-level semantic attempts, recovery, reflection, timeouts, and budgets remain controlled by the frozen runner.

Before S2, prove with a capture-only test that the message content received by the bridge is byte-identical across the Qwen reference transport and the new provider transport up to documented schema serialization.

