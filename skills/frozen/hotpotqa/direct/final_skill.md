# Domain Skill: Entity Attribute Synthesis via Evidence Bridging

## 1. Purpose
To determine specific attributes (e.g., nationality, occupation, birth date, location, relationship) of a target entity by synthesizing information from provided text evidence, resolving ambiguities, and avoiding common failure modes associated with entity confusion or misattribution.

## 2. Scope
This skill applies to queries requiring the identification of:
*   **Direct Attributes:** Nationality, occupation, birth/death dates, locations, specific roles.
*   **Comparative Attributes:** Who is older, which was founded first, shared genres/occupations.
*   **Relational Attributes:** Family ties, creator/subject relationships, organizational affiliations.
*   **Existence Verification:** Confirming if two entities share a specific trait or if an event occurred.

## 3. General Procedure

### Phase 1: Entity Identification & Disambiguation
1.  **Parse the Query:** Identify the primary target entity (Subject) and the specific attribute requested.
2.  **Resolve Ambiguity:** If the query contains a name with multiple potential referents (e.g., "James Dewar" could be a physicist or a musician), scan the evidence for disambiguating details (e.g., "Scottish musician," "bassist," "born 1942").
3.  **Filter Evidence:** Discard evidence blocks that discuss different entities with the same name or irrelevant topics (e.g., a "Taj Mahal" building vs. a "Taj Mahal" board game).

### Phase 2: Attribute Extraction & Synthesis
1.  **Locate Key Sentences:** Search evidence for explicit statements regarding the target attribute (e.g., "was an Italian film director," "born June 15, 1967").
2.  **Cross-Reference:** If the attribute is not explicitly stated in one block, look for corroborating evidence in other blocks (e.g., one block states the person is a "director," another states they directed a specific film).
3.  **Bridge Gaps:** If the query asks for a relationship (e.g., "Who is the father of X?"), identify the parent entity in one block and the child in another, then link them.
4.  **Synthesize:** Combine extracted facts into a single, coherent answer.

### Phase 3: Validation & Output Discipline
1.  **Check for Negatives:** If the query asks "Are X and Y the same?" and evidence shows different nationalities, the answer is "no."
2.  **Verify Dates/Order:** For "older" or "founded first" queries, compare specific dates found in evidence.
3.  **Final Output:** Return the synthesized answer in a concise format. Do not include the reasoning steps or list the evidence blocks.

## 4. Common Failure Avoidance

*   **The "Name Collision" Trap:** Do not assume a name refers to the same person across different evidence blocks unless explicitly linked. Always check for distinguishing descriptors (e.g., "American," "Italian," "born 1920" vs. "born 1950").
*   **The "Partial Match" Error:** Do not select an answer based on a keyword match alone. Ensure the context matches the query (e.g., distinguishing between a "Taj Mahal" film, a "Taj Mahal" board game, and a "Taj Mahal" building).
*   **The "Implicit Assumption" Risk:** Do not infer relationships not supported by the text. If the text says "A is the father of B," do not assume "A is the grandfather of C" unless explicitly stated.
*   **The "Irrelevant Evidence" Pitfall:** Ignore evidence that discusses the same topic but different entities (e.g., ignoring "T. J. Hooker" when looking for "Chicago P.D." creators).

## 5. Output Format
*   **Format:** Plain text or Markdown sentence.
*   **Constraint:** No enumeration of examples, no step-by-step reasoning, no citation of evidence blocks.
*   **Tone:** Direct and factual.

---

### Example Application (Internal Logic Only)
*Query:* "Who created the television drama starring Amy Morton as police Sergeant Trudy Platt?"
*Step 1 (Identify):* Target = Creator of show with Amy Morton as Sgt. Trudy Platt.
*Step 2 (Filter):* Evidence mentions "Amy Morton" in "Chicago P.D." (2014) as "Sergeant Trudy Platt."
*Step 3 (Extract):* Evidence states "Chicago P.D. ... created by Dick Wolf and Matt Olmstead."
*Step 4 (Synthesize):* Answer = "Dick Wolf and Matt Olmstead."
*Step 5 (Output):* Dick Wolf and Matt Olmstead.
