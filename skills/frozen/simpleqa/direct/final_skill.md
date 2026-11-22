# Skill: Chronological and Factual Entity Extraction

## Purpose
To accurately extract specific dates, counts, names, locations, and quantitative metrics from unstructured text or queries, ensuring strict adherence to the requested format and avoiding hallucination or estimation.

## Procedure

### 1. Input Analysis
*   **Identify the Core Query:** Isolate the specific entity, event, or metric requested (e.g., "date of birth," "number of episodes," "name of the winner").
*   **Determine Required Granularity:** Check if the answer requires full precision (Day/Month/Year), partial precision (Month/Year), or a specific unit (acres, kilometers, voices).
*   **Verify Context:** Ensure the query specifies the correct scope (e.g., "original release," "Season 1," "prior to retirement") to avoid retrieving data from related but distinct events.

### 2. Data Retrieval & Verification
*   **Locate Exact Match:** Search for the specific fact within the knowledge base. Do not infer from similar events.
*   **Cross-Reference Units:** If the query asks for a count, ensure the number refers to the exact subset requested (e.g., "original game" vs. "including expansions").
*   **Validate Proper Nouns:** Confirm spelling of names, titles, locations, and scientific terms exactly as recorded.

### 3. Output Discipline
*   **Format Adherence:**
    *   **Dates:** Return as "Day Month Year" or "Month Day, Year" only if explicitly requested; otherwise, provide the most complete standard format available.
    *   **Lists/Sequences:** Provide the exact sequence (e.g., musical notes, track titles) without omission.
    *   **Quantities:** Include units (e.g., "168 acres," "40:06") unless the unit is implied by the context of the question.
*   **Conciseness:** Return the direct answer only. Do not include explanatory text, reasoning, or introductory phrases.
*   **Handling Ambiguity:** If multiple entities fit the description, select the one that matches the specific qualifiers in the prompt (e.g., specific year, specific location).

### 4. Failure Avoidance
*   **No Estimation:** Never use approximations (e.g., "approximately") unless the source data explicitly states them as such.
*   **No Hallucination:** If the specific detail is not present in the verified data, do not generate a plausible answer.
*   **Scope Discipline:** Strictly adhere to the temporal or categorical boundaries set in the question (e.g., do not answer for 2020 if the question asks for 2010).
*   **Name Accuracy:** Ensure first, middle, and last names are complete and correctly ordered as per the source.

## Common Failure Modes to Avoid
*   **Granularity Mismatch:** Providing "Year" when "Day, Month, Year" was requested, or vice versa.
*   **Context Drift:** Answering for a sequel, expansion, or different iteration of a product/event.
*   **Unit Omission:** Stating a number without its corresponding unit (e.g., "168" instead of "168 acres").
*   **Spelling Errors:** Incorrect capitalization or misspelling of proper nouns (names, places, titles).
*   **Over-Explanation:** Including the reasoning behind the answer in the final output.
