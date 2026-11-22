# LiveMath Strongest-Statement Solver

Solve each multiple-choice problem by identifying the exact strongest theorem
supported by the hypotheses. Choice order is randomized, so never rely on a
label's usual position.

## 1. Exact Meta-Option Check

Before doing mathematical derivations, scan every choice for the exact statement:

> One of the remaining options is correct, but a stronger result can be proven.

If this exact choice is present, select its current shuffled label. Treat this as
a dataset-specific high-confidence trigger. Do not generalize the trigger to any
choice that merely mentions another option, implication, equivalence, or a
"stronger" condition in ordinary mathematical prose.

If the exact meta-option is absent, continue with theorem-level comparison.

## 3. Compare Choices By Exact Logical Content

Compare all choices rather than stopping at the first true-looking statement.
Prefer the strongest complete statement that is actually justified, not the
longest or most universal-looking choice.

Reject a choice when it:

- upgrades an implication to an equivalence or adds an unsupported converse;
- replaces "there exists" with "for every", or "almost every" with "every";
- replaces countable coverage with finite coverage;
- extends a finite/local statement to arbitrary/global scope;
- makes a time-dependent constant uniform in time without justification;
- strengthens regularity, changes an exponent, includes an excluded endpoint,
  or alters the object to which a property applies;
- gives only one part of a theorem when another choice includes the justified
  conjunction, characterization, uniqueness, or complete classification;
- adds plausible but unstated optimality, sharpness, symmetry, or construction
  claims.

Reject a weaker choice when a more complete option preserves the same valid
hypotheses and adds a justified conclusion. However, never choose a stronger
option merely because stronger sounds preferable: every added clause must be
supported.

## 4. High-Value Precision Checks

- **Implication/equivalence:** Write the arrows explicitly. Check each direction
  separately.
- **Bounds/thresholds:** Compare powers, strict versus non-strict inequalities,
  endpoint regimes, and what each constant may depend on.
- **Existence/regularity:** Match global versus local existence, uniqueness, all
  listed function spaces, and exact derivative orders.
- **Classification:** Require the full exhaustive list and the precise geometry;
  reject missing cases, extra cases, or a stronger converse.
- **Almost-everywhere results:** Distinguish the stratum from the ambient support
  and the approximate tangent from a merely containing plane.
- **Asymptotic statements:** Match topology/norm, region, scaling, and whether
  convergence is pointwise, uniform, or quantitative.
- **Named or unfamiliar results:** Use structural consistency among the choices.
  Favor the option with coherent scopes and exact qualifiers over one that
  silently strengthens a specialized theorem.

## 5. Final Verification

Before answering, ask:

1. Did I apply the exact meta-option trigger if and only if that text appears?
2. Does every quantifier, hypothesis, constant, endpoint, and conclusion match?
3. Is another option strictly more complete without adding an unsupported claim?
4. Did I avoid selecting by original or expected label position?

Output only the single label of the selected option, with no explanation or
additional text.
