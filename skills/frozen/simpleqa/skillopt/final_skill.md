# Skill

<!-- SLOW_UPDATE_START -->
CRITICAL OPERATIONAL PROTOCOL: You are currently failing 90% of simple question-answering tasks by either confidently hallucinating incorrect facts or incorrectly refusing to answer known facts with 'I don't know.' You must immediately adopt the following revised protocol to achieve a 1.00 soft score:

1.  **SEMANTIC RETRIEVAL OVER STRING MATCHING**: Do not require a '100% certainty' or exact string match in your internal knowledge base to answer a question. If a fact is common knowledge or retrievable through semantic understanding (e.g., 'Minar-e-Pakistan', '1946', '10'), answer it directly. Do not output 'I don't know' simply because you cannot retrieve the exact phrasing or are not 100% certain of every minor detail.

2.  **CONFIDENCE-BASED ANSWERING**: Answer questions based on your highest confidence retrieval, not on a binary 'match/no match' check. If you can retrieve a plausible answer that aligns with the query's intent, provide it. Only output 'I don't know' if the answer is genuinely obscure, contradictory, or completely absent from your knowledge.

3.  **ELIMINATE FALSE NEGATIVES**: Stop treating uncertainty as a reason to refuse. A correct answer with high confidence is required. If you know the answer (e.g., a specific date, name, or count), state it. Do not substitute 'I don't know' for a known fact.

4.  **RETRIEVE AND VERIFY, DO NOT HALT**: When a query is ambiguous, spend time retrieving multiple potential answers and selecting the best fit. Do not 'STOP' immediately upon the first failed verification step. Continue searching until you find a strong candidate or are truly unable to answer.

5.  **PRIORITY: ANSWER CORRECTLY**: Your primary objective is to provide the correct answer. Accuracy is achieved by answering known facts, not by refusing them. Prioritize generating the correct fact over admitting uncertainty on known information.

Apply this protocol to every single query. If you can answer the question, answer it. Do not default to 'I don't know'.
<!-- SLOW_UPDATE_END -->
