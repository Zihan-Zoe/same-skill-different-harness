# E00–E02 development evaluation protocol

## Isolation and provenance

E00 reads the prior Qwen audit index and verifies every selected raw result SHA256.
It requires nine expected benchmark views, eight actions, three repeats and identical
task ID sets across cells. SimpleQA uses the completed common-grader final scores,
checking the original answer source hash. No model calls or GPU changes occur.

E01 assigns SHA256(seed=42, group ID) buckets to train/validation/test with nominal
60/20/20 proportions, without looking at scores. Actual proportions may differ.
All configurations and repeats share one group. Hotpot views use one canonical ID;
SQuAD questions share article groups; Spreadsheet IDs share the prefix before '-'.
Other benchmarks group by canonical task. This conservative grouping is not a
completed semantic near-duplicate audit. Skills' training/selection exposure also
requires further review. Historical results have already been analyzed; this is a
router-development holdout, not a fresh untouched system test.

The first version is task-only and has no learned features. feature_allowlist.csv
defines the contract for later feature extraction; score and task ID never enter a
predictor. H4 is never a deployment action.

## Estimands and selection

Native hard success/exact match is the common [0,1] quality measure. These are
different task semantics: all benchmark scores are reported, alongside an equal
benchmark macro average. The two Hotpot variants have separate macro weights but
are resampled together. F1 is not substituted for exact match.

One best fixed action is chosen using training tasks' macro mean quality and
evaluated on validation tasks. Within each validation task, choose a reference
action using two repeats and evaluate it on the third; rotate all three choices.
Ties use the lexicographically first action. This estimates a noisy, retrospective
reference, not an attainable router or a precise mathematical oracle. Repeats may
share systematic errors; cross-fitting does not remove that uncertainty.

Report reference minus fixed quality, preserving negative values, and the fraction
of tasks whose selected reference changes across folds. Uniform-random expected
quality is an explicit **unmatched-cost diagnostic** only. It is not the required
cost-matched random-mixture baseline.

95% percentile intervals use 2,000 seeded bootstrap resamples of grouped tasks,
stratified by benchmark family. SQuAD article and Spreadsheet template clusters
stay intact; related Hotpot views are resampled together. This captures task
composition uncertainty conditional on recorded executions and fixed action;
it does not capture retraining, provider drift or the entire selection process.

## Cost and missingness gates

Top-level usage fields are retained as observed resource metadata, not full cost.
Absent or incomplete cost, latency, runtime and provenance fields remain null or
unknown. No dollar cost, latency frontier, cheapest action, cost-matched mixture
or cost-sensitive headroom is reported from incomplete ledgers.

Coverage missingness fails the pipeline instead of deleting tasks. Saved scored
errors remain in the dataset; original failures are not reclassified or rerun by
this analysis. A broader cause/usage audit is still required before cost analysis.

## Completion decision

E00/E01 implementations and the quality-only E02 pilot are executable now.
Full E00 sign-off requires remaining provenance/feature/cost audits. Full E02
sign-off requires complete comparable cost measurements and a cost-matched mixture.
Positive quality headroom is evidence to continue that audit and a simple router
pilot, not proof of positive deployment utility. No universal significance or
headroom threshold is imposed. Test confirmation belongs to E13 after freezing.
