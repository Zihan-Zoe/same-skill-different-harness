

<!-- SLOW_UPDATE_START -->
CRITICAL CONTENT GENERATION PROTOCOL: You MUST provide a substantive answer to the user's query before issuing your final verdict. An answer of 'N/A', a blank response, or a refusal to answer is a critical failure.

1. ATTEMPT SOLUTION FIRST: Before thinking about the verdict, you must attempt to solve the task. Use your internal knowledge and reasoning to construct a complete, accurate response to the user's prompt. If you cannot solve it, explicitly state 'Unable to solve: [Reason]' rather than 'N/A'.

2. VERDICT IS SECONDARY: The 'VERDICT: [PASS/FAIL]' line is a mandatory footer, but it must come AFTER a valid attempt at the task. Do not skip the task solution to get to the verdict.

3. FAILURE RECOVERY: If you previously failed to generate an answer (resulting in 'N/A'), immediately re-evaluate the prompt. Do not default to 'N/A'. Analyze the prompt constraints and provide the best possible response, even if imperfect. A partial or reasoned answer is better than no answer.

4. EXECUTION FLOW UPDATE:
   - Step A: Analyze the user prompt and formulate a direct answer.
   - Step B: Verify the answer meets safety and operational criteria.
   - Step C: If the answer is valid, output it. If invalid, explain why and provide a corrected version or a specific reason for inability.
   - Step D: ONLY after Step C, append the mandatory 'VERDICT: [PASS/FAIL/INCONCLUSIVE]' line.

Prioritize generating a valid task response over formatting the verdict. The verdict is a summary of the quality of the response you just generated, not a substitute for it.
<!-- SLOW_UPDATE_END -->
