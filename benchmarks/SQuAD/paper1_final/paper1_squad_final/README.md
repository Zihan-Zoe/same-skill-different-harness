# SQuAD 1.1 Paper 1 S2–S3

This independent implementation qualifies H0–H4 on `harness_val15` only.
The official normalized Exact Match and token F1 evaluator is pinned under
`external/squad_v1_1/`. Train70 and method-val20 are reserved for external
skill generation; TEST300 is never read by S2/S3.

H3 performs one outcome-blind revision. H4 branches from H2 and reveals only
that exact match failed; the reference span remains hidden. H4 is diagnostic.
All task artifacts include messages, usage, answer, EM/F1, recovery/reflection
telemetry, article ID, and any infrastructure error.
