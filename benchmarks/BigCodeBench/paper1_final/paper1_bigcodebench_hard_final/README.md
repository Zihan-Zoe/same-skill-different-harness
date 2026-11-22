# BigCodeBench-Hard Paper 1 v2

This independent implementation freezes BigCodeBench-Hard v0.1.4 Instruct as
train70, method-val20, harness-val15, and locked-test43. It evaluates four
fixed arms (`no_skill`, `direct_synthesis`, `skillopt`, and `trace2skill`) under
H0--H4. H3 and diagnostic H4 branch independently from H2.

Generated code is executed only by the pinned official evaluator at revision
`09dd993f46c3fbf3a799465bb96d524edcb0b199`, inside a read-only, network-disabled
Bubblewrap sandbox. S0 fails closed unless every dependency named by the public
validation/test records imports and all 15 harness-validation tasks are
accounted for: 14 canonical solutions pass, while the one official test that
requires live internet must fail with the frozen network-disabled signature.
Locked-test canonical solutions are never used for S0.

Use `scripts/setup_bigcode_sonnet_v2.sh`, then follow
`COLLABORATOR_HANDOFF_SONNET_V2.md`. S2 qualifies all four arms, S3 freezes the
20 validation cells, S4 runs three repeats, and `S4-finalize` verifies all 2,580
locked-test executions. Result JSON preserves model responses, extracted code,
evaluation attempts, conversation history, usage, and measurement-only telemetry.
