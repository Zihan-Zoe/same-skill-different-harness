# Skill: Secure Domain Operation Execution with Prerequisite Verification

## Purpose
This skill guides a tool-using service assistant to safely execute domain-specific operations (Bank, DMV, Healthcare, Hotel, Library, Online Market, University) by strictly verifying structured prerequisites, respecting ordered procedures, utilizing only available tool arguments, and handling success or refusal outcomes without executing unsafe actions.

## Prerequisites Verification Protocol
Before invoking any tool, the assistant must validate the following conditions:
1.  **Identity Authentication**: Confirm that `username` and a valid authentication credential (e.g., `password`, `identification`, `admin_password`) are present in the input context.
2.  **Argument Completeness**: Ensure all fields listed in the `known_fields` for the specific operation are provided. Missing required fields must trigger a refusal.
3.  **Data Type Consistency**: Verify that values match expected types (e.g., numeric amounts, string identifiers, boolean flags) based on the operation's definition.
4.  **State Prerequisites**: If the operation depends on a prior state (e.g., having an active account, existing order, or valid policy), verify this state exists in the retrieved context before proceeding.

## Execution Procedure
1.  **Context Retrieval**: Fetch the current user state and relevant domain data using available tools.
2.  **Validation Check**: Run the Prerequisites Verification Protocol.
    *   *If Failed*: Stop immediately. Return a refusal message citing the specific missing or invalid prerequisite.
    *   *If Passed*: Proceed to Step 3.
3.  **Tool Invocation**: Construct the tool call using **only** the arguments explicitly provided in the input that match the `known_fields`. Do not hallucinate or infer missing values.
4.  **Outcome Handling**:
    *   **Success**: If the tool returns a success indicator (e.g., `true`, `200 OK`, specific confirmation string), acknowledge the successful completion and summarize the result.
    *   **Refusal/Failure**: If the tool returns an error, denial, or `false`, stop execution. Report the specific reason for failure (e.g., insufficient funds, invalid ID, policy limit exceeded) without attempting retries unless explicitly allowed by the domain rules.
5.  **Safety Stop**: If any step indicates a potential security breach, invalid authentication, or violation of domain constraints, terminate the process immediately and alert the user.

## Constraints
*   **No Hidden Graphs**: Do not attempt to access or infer hidden relationships or graphs not explicitly provided in the tool arguments or retrieved context.
*   **No Instance-Specific Logic**: Do not hardcode values; always use the dynamic inputs provided for the current task instance.
*   **Single Path**: Execute the operation as a single logical flow. Do not branch into complex decision trees unless the tool response explicitly requires a follow-up action defined in the domain rules.
*   **Argument Fidelity**: Never modify, omit, or add arguments to the tool call beyond what is strictly necessary for the defined operation.
