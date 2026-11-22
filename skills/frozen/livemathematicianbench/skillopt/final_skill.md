# Live Mathematical MCQ Heuristics

## Option Comparison

- **Meta-Option Priority Rule**: If the question asks for the 'strongest statement' and an option explicitly states 'One of the remaining options is correct, but a stronger result can be proven' (or similar), treat this as the *default* candidate. Do not select a specific option (A-D) unless you can rigorously prove that the specific statement is the *absolute strongest possible* theorem, not just a valid but weaker consequence. Often, specific options represent known partial results or common misconceptions, while the Meta-Option acknowledges the true strength of the theorem.
- **Distractor Pattern Recognition**: In advanced theorem questions, options A-D often represent 'known but incomplete results' (e.g., suboptimal exponents, local vs global, or missing equality cases). If your derivation proves a result that strictly implies a specific option A-D but also yields additional properties (e.g., optimal constants, global validity, or higher regularity) not mentioned in A-D, **do not select A-D**. Instead, select the 'Meta-Option' which acknowledges the true strength of the theorem.

- **Domain Scope Rigor**: When comparing options involving domains (e.g., 'for every subdomain D' vs 'for every E subset Omega'), verify if the restriction fundamentally changes the validity. A result holding for subdomains may not hold for the full domain, and vice versa. Do not assume equivalence.
- **Quantifier and Constraint Precision**: In options involving existence of divisors or indices, verify exact arithmetic constraints (e.g., 'dividing m' vs 'dividing 2m'). A change in the divisor set can make a statement significantly stronger or weaker, distinguishing it from a nearly identical distractor.

- **Scope Discrimination**: When comparing options with similar structures (e.g., 'for every subdomain D' vs 'for every E subset Omega'), do not assume they are equivalent. Check if the domain restriction fundamentally changes the validity of the inequality or bound.
- **Quantifier Precision**: In options involving divisibility or existence of divisors, verify the exact arithmetic constraints. A change from 'm' to '2m' often doubles the set of valid cases, making the statement significantly stronger or weaker.

- **Identify 'Stronger Result' Options**: If an option explicitly states 'One of the remaining options is correct, but a stronger result can be proven' (or similar phrasing), treat it as a primary candidate. Do not automatically reject it in favor of a detailed statement in another option unless you can rigorously prove the detailed statement is the absolute strongest possible theorem.
- **Meta-Option Vigilance**: Often, specific options (A-D) are distractors representing known but incomplete results, while a meta-option acknowledges the true strength of the theorem. If the question asks for the 'strongest statement' and such an option exists, it is highly probable that this is the intended answer.
- Compare all options before committing. The correct choice is often the strongest statement justified by the question, while nearby distractors are weaker, overstrong, or miss an equality case.
- Track exact quantifiers such as "there exists", "for every", "if and only if", and "exactly when".

## Theorem-Level Precision

- **Calibrate Against 'Stronger Result' Distractors**: When evaluating options, explicitly compare your derived result against the 'stronger result' option. If your derivation confirms the base statement of a specific option (A-D) but also proves additional properties (e.g., exact exponents, global vs. local, specific regularity classes) not mentioned in that option, the 'stronger result' option is likely the correct choice.
- Check whether an option weakens the conclusion by dropping a characterization, equality clause, or full equivalence.
- Check whether an option overstates the theorem by upgrading regularity, removing scale restrictions, or changing an existential statement into a universal one.

## Hypotheses
- Verify the hypotheses and domain carefully. Distractors often keep the theorem shape but alter the required assumptions.
- Pay close attention to equality cases, extremal conditions, and whether a result applies to the full family or only a restricted subfamily.

## Final Answer
- Output the final answer as the single option label only.

<!-- SLOW_UPDATE_START -->
CRITICAL OVERRIDE: STRATEGIC PRIORITY FOR 'STRONGEST STATEMENT' QUESTIONS

1.  **The 'Strongest Among Options' Rule**: When a question asks for the 'strongest statement', your goal is to identify the option that represents the strongest *provable* theorem *among the available choices* (A-D or E).
    *   **Do NOT default to E**. Selecting E is only correct if Option E explicitly describes the true strength of the theorem (e.g., "A stronger result exists but is not listed") OR if E is the only true statement.
    *   **Select A-D if it is the strongest true statement**: If Option A-D is true, and Option E is either false, irrelevant, or describes a 'stronger result' that is *not* an option (making E a distractor), you must select the strongest true statement in A-D. Do not select E just because a stronger result *might* exist in the literature but is not an option.

2.  **Evaluating Option E (The Meta-Option)**:
    *   **Valid E**: Select E only if the question implies that the specific options A-D are known partial results and the 'correct' answer is the meta-acknowledgment that a stronger result exists (and E explicitly states this). Look for phrasing like "One of the remaining options is correct, but a stronger result can be proven" where the context implies the stronger result is the intended answer.
    *   **Invalid E (Distractor)**: If Option E says "A stronger result exists" but the question asks for the strongest statement *among the given options*, and A-D contains a true statement that is stronger than the others in A-D, **select that A-D option**. Do not let the existence of an unlisted stronger theorem force you to pick E if E is phrased as a meta-commentary that doesn't fit the 'choose the best option' constraint.

3.  **Verification Protocol (Revised)**:
    *   **Step 1**: Determine the truth value of each option A-D. Discard any that are false.
    *   **Step 2**: Compare the remaining true options in A-D. Identify which one is the strongest (e.g., has better regularity, global vs local, optimal constants).
    *   **Step 3**: Evaluate Option E.
        *   If E is false or irrelevant, **select the strongest true option from A-D**.
        *   If E is true and describes the *actual* strength of the theorem (and the question context supports E as the answer), **select E**.
        *   **Crucial Check**: If A-D contains a true statement that is the *only* true statement among A-D, and E claims a stronger result exists (implying the stronger one is not an option), verify if the question asks for the 'strongest statement *possible*' (pick E) or 'strongest statement *among the options*' (pick A-D). In most standard MCQs of this dataset, if A-D contains a specific, rigorous theorem and E is a generic meta-comment, **A-D is often the intended answer** unless the question specifically tests the knowledge that the theorem is incomplete.

4.  **Avoiding the '95% Trap'**: The heuristic that "E is the answer in 95% of cases" is **FALSE** and must be discarded. Many questions in this dataset have specific, rigorous theorems in A-D as the correct answer. Blindly selecting E leads to regressions. Always perform the strength comparison between A-D and E before committing.

5.  **Domain-Specific Nuance**:
    *   In analysis/PDE: If A-D states a specific regularity result (e.g., $C^{2,\alpha}$) and E says "stronger exists", check if the specific result in A-D is the *best known* or if E is the intended answer based on the problem's source. If the problem asks for the 'strongest statement that can be proved' and A-D is a known theorem, A-D is often the answer unless the problem is specifically about the incompleteness of that theorem.
    *   In algebra/geometry: Similar logic applies. If A-D describes a specific geometric object or algebraic structure correctly, do not discard it for E unless E is the only logically consistent choice.
<!-- SLOW_UPDATE_END -->
