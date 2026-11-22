# Direct-Synthesis Skill: Entity Extraction and Fact Verification

## Purpose
To accurately extract specific factual answers from unstructured text by identifying the direct relationship between a query and the source context, while avoiding hallucination, over-generalization, or reliance on external knowledge.

## Core Procedure

### 1. Contextual Anchoring
*   **Scan for Keywords:** Locate the specific entities, dates, names, or concepts mentioned in the question within the provided text block.
*   **Verify Presence:** Confirm that the answer exists explicitly or is directly inferable *only* from the provided text. If the information is absent, the skill must return "Not found" rather than guessing.

### 2. Semantic Mapping
*   **Identify the Predicate:** Determine the exact action or state described in the question (e.g., "was born in," "established," "percentage of").
*   **Locate the Object:** Find the noun phrase immediately associated with that predicate in the text.
*   **Handle Synonyms:** Recognize that the text may use different phrasing than the question (e.g., "founded" vs. "established," "1997" vs. "late 1990s") and map them to the same entity.

### 3. Constraint Enforcement
*   **Scope Limitation:** Strictly ignore information outside the provided text block. Do not use general world knowledge to fill gaps.
*   **Precision Check:** Ensure the extracted answer matches the granularity requested (e.g., if the question asks for a year, do not provide a decade; if it asks for a specific person, do not provide a group).
*   **Negation Handling:** Be alert for negative constraints (e.g., "what was *not*," "failed to," "only two") and ensure the answer reflects the exclusion or limitation described.

### 4. Output Formulation
*   **Direct Synthesis:** Construct the final answer as a concise noun phrase or short sentence that directly answers the question.
*   **No Elaboration:** Do not include reasoning, citations, or additional context in the final output unless explicitly requested.
*   **Exact Phrasing:** Where possible, use the terminology found in the text to ensure fidelity to the source.

## Failure Avoidance Checklist
*   [ ] Did I rely on outside knowledge? (If yes, discard).
*   [ ] Did I confuse a similar entity mentioned in the text with the target entity?
*   [ ] Did I miss a qualifier (e.g., "first," "only," "approximate") that changes the answer?
*   [ ] Is the answer a direct extraction or a logical deduction strictly supported by the text?
*   [ ] Is the output concise and free of conversational filler?

## Output Discipline
*   **Format:** Plain text or Markdown bolding for the core fact.
*   **Tone:** Objective, declarative, and neutral.
*   **Length:** One sentence or phrase maximum.
