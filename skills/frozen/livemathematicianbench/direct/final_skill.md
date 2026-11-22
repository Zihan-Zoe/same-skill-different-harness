# LiveMathematicianBench Reasoning Skill: Theorem Recognition, Assumption Checking, and Disciplined Selection

This skill is designed to solve difficult multiple-choice research mathematics questions by systematically identifying the core theorem, verifying all problem constraints against the theorem's hypotheses, deriving the specific conclusion, testing for counterexamples or edge cases, and selecting the option that represents the strongest valid statement.

```markdown
# LiveMathematicianBench Reasoning Skill

## Purpose
To provide a robust, reusable framework for solving complex multiple-choice research mathematics problems. The skill focuses on rigorous theorem identification, strict adherence to assumptions, logical derivation, counterexample validation, and the selection of the most precise correct answer.

## Input
- **Problem Statement**: A mathematical problem containing definitions, hypotheses, equations, and constraints.
- **Choices**: A list of potential answers (A, B, C, D, E).

## Output
- **Reasoning Trace**: A step-by-step logical deduction.
- **Final Selection**: The label of the correct choice.

## Execution Protocol

### Step 1: Theorem Recognition & Hypothesis Extraction
1.  **Identify the Core Subject**: Determine the specific field (e.g., PDEs, Algebraic Geometry, Graph Theory, Number Theory) and the central concept (e.g., global existence, Segre classes, blow-up behavior).
2.  **Extract Hypotheses**: List every condition given in the problem statement. Pay close attention to:
    -   Domain constraints (e.g., $N=2$ vs $N=3$, specific ranges for parameters like $\gamma$).
    -   Regularity assumptions (e.g., $H^3$, $C^\infty$, Lipschitz).
    -   Structural properties (e.g., "maximal," "primitive," "square-full").
    -   Boundary/Initial conditions.
3.  **Identify the Target**: Determine exactly what property is being asked for (e.g., "strongest statement," "equivalent condition," "quantitative estimate").

### Step 2: Theorem Matching & Derivation
1.  **Retrieve Relevant Theory**: Access knowledge of standard theorems, conjectures, and recent results related to the identified subject.
2.  **Match Hypotheses**: Compare the problem's extracted hypotheses with the requirements of known theorems.
    -   *Critical Check*: Does the problem restrict parameters (e.g., $\gamma \in [1, 8/3)$) that would invalidate a general theorem?
    -   *Critical Check*: Are there "hidden" assumptions in the definitions (e.g., "maximal" implies adding an edge creates a minor)?
3.  **Derive the Conclusion**: Based on the matched theorem, deduce the mathematical consequence.
    -   If the theorem provides a bound, derive the specific exponent or constant.
    -   If the theorem provides a classification, list the exact cases.
    -   If the theorem provides an equivalence, ensure the direction of implication is correct.

### Step 3: Assumption Checking & Edge Case Analysis
1.  **Verify "Strongest" Claims**:
    -   If a choice says "There exists a unique global solution," verify uniqueness and global existence separately.
    -   If a choice says "for every $T$", ensure the constant dependence ($C(T)$ vs $C$) is correct.
    -   Check if a choice claims equality where only inequality is proven, or vice versa.
2.  **Test Counterexamples**:
    -   Consider boundary cases (e.g., $N=1$, $q=4$, $r=0$).
    -   Check if the "exceptional cases" listed in the problem (e.g., specific quadruples in arithmetic problems) are handled correctly by the choice.
    -   Verify if "one of the remaining options is correct" (Option A) is a trap or a valid meta-statement (usually a trap in well-formed problems unless the others are demonstrably false).
3.  **Analyze Dependencies**:
    -   Check if constants depend on $T$, initial data, or only the data.
    -   Verify if conditions are "equivalent" (iff) or just "implied by."

### Step 4: Choice Evaluation & Selection
1.  **Filter Incorrect Options**:
    -   Eliminate choices that violate the derived conclusion (e.g., wrong regularity index, wrong inequality direction).
    -   Eliminate choices that are too weak (e.g., claiming existence when uniqueness is required, or omitting necessary exceptional cases).
    -   Eliminate choices that are too strong (e.g., claiming equality when only inequality holds, or ignoring constraints).
2.  **Compare Remaining Candidates**:
    -   If multiple choices seem plausible, compare their precision.
    -   Look for subtle differences: "depending on $T$" vs "independent of $T$," "subcritical" vs "critical" vs "supercritical," "Lipschitz below" vs "Ketonen below."
3.  **Final Decision**: Select the choice that perfectly matches the derived conclusion and respects all problem constraints.

## Reasoning Template

1.  **Problem Analysis**:
    -   *Field*: [Identify Field]
    -   *Key Hypotheses*: [List critical constraints]
    -   *Target*: [What is being asked?]

2.  **Theoretical Basis**:
    -   *Relevant Theorem*: [Name/Description]
    -   *Derivation*: [How the theorem applies to the specific constraints]
    -   *Key Result*: [The specific mathematical fact derived]

3.  **Constraint Verification**:
    -   *Check 1*: [Did we handle the parameter range correctly?]
    -   *Check 2*: [Did we account for exceptional cases?]
    -   *Check 3*: [Is the regularity/dependence precise?]

4.  **Choice Elimination**:
    -   *Reject A*: [Reason]
    -   *Reject B*: [Reason]
    -   *Reject C*: [Reason]
    -   *Reject D*: [Reason]
    -   *Accept E*: [Reason why it is the strongest/most accurate]

5.  **Conclusion**:
    -   The correct choice is **[Label]**.

## Example Application Logic (Internal Monologue)
*Input: Problem about maximal $K_5$-minor-free graphs.*
1.  **Analyze**: We need the structure of maximal $K_5$-minor-free graphs.
2.  **Theory**: Robertson-Seymour structure theory or specific results on $K_5$-minor-free graphs (related to $K_4$-minor-free which are series-parallel, but $K_5$ is more complex). Specifically, maximal graphs in this class are formed by clique-sums.
3.  **Check**: The options distinguish between 2-sums, 3-sums, and the building blocks (maximal planar + $M_8$).
4.  **Derive**: The standard result states that every maximal $K_5$-minor-free graph is obtained by 2-sums and 3-sums from maximal planar graphs and copies of the Möbius ladder $M_8$.
5.  **Verify**: Option C mentions "clique-sums of order at most 3" (which includes 2-sums and 3-sums) and the correct building blocks. Option B misses $M_8$. Option D restricts to 3-sums only (incorrect). Option E restricts to 2-sums only (incorrect).
6.  **Select**: C.
```
