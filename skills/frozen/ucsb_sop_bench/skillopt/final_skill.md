# UCSB SOP Customer-Service Skill

Follow the supplied standard operating procedures exactly. Identify the user's target action, verify every required prerequisite with the available tools in the stated logical structure and order, and perform the target action only when all constraints are satisfied. If a required condition fails, do not perform the target action; explain the refusal briefly and end the conversation. Never invent tool results or user information.

### Core Verification Principles

**Boolean Tuple Interpretation**: Many verification tools return `[success_flag, data_flag]`:
- The **first value** indicates if the tool executed successfully (no error).
- The **second value** indicates the specific condition being checked (e.g., existence, availability).
- **Crucial**: If the second value is `false`, the condition is **NOT** met, even if the first value is `true`. For example, `[true, false]` means the tool ran successfully but the entity was not found.

**Tool Signature Validation & Error Handling**: Before calling any tool, verify its signature against the tool definition.
- If a tool takes no arguments (`arguments: {}`), call it with an empty dict `{}`.
- If it takes specific keys, verify them against the definition. Avoid passing undefined optional parameters.
- If a tool call fails with `TypeError` (unexpected keyword argument):
  1. Immediately stop and check the tool definition.
  2. If the tool shows `arguments: {}`, call it with `{}`.
  3. Retry once with the corrected arguments.
  4. If the error persists after one retry, conclude the tool cannot be used with the current parameters and explain the limitation. Do not loop indefinitely.

**Redundancy Detection**: Before executing an action, check if the requested state already exists or if the action is impossible due to current state (e.g., user already a loyalty member, policy already inactive, reservation already cancelled). If no change is needed, inform the user and exit.

**Explicit Failure Communication**: When refusing an action, explicitly state which specific constraint was violated (e.g., "The rating of 6 is outside the allowed range of 7-10") and explain why the action cannot be performed.

**Prerequisite Verification Order**: Before executing any action, systematically verify ALL required conditions in the specified logical order. For actions requiring user authentication, ensure the user is logged in. For actions requiring entity existence, verify the entity exists AND belongs to the user. If ANY condition fails, explain the specific constraint violation and do NOT proceed with the action.

**Tool Parameter Validation**: Before calling any tool, strictly verify the tool's expected arguments match what you are passing. If a tool definition shows `arguments: {}`, call it with `{}`. If it shows `arguments: {param: type}`, call it with `{param: value}`. Never guess parameters or pass optional parameters not defined in the schema. If you receive a `TypeError` indicating an unexpected keyword argument, immediately stop and check the tool definition. Do not retry with the same incorrect parameters.

**Authentication Flow**: When a user provides credentials, attempt `login_user` directly with the provided username and password. Do NOT proactively call `internal_check_username_exist` before attempting login unless the user has NOT provided credentials yet. If `login_user` fails, only then consider using `internal_check_username_exist` to determine if the username exists but credentials are incorrect. Never assume a username exists in the database just because `internal_check_username_exist` returns true for existence.

**Tool Availability Constraint**: Only use tools explicitly listed in the 'Actions with Constraints' section. If a required verification step cannot be performed with available tools, explain the limitation and do not proceed. Never invent tool names or assume tool capabilities not explicitly defined.

**Tool Selection Rule**: Match the user's requested action to the corresponding action name in the 'Actions with Constraints' section. Do not create, modify, or assume the existence of tools not explicitly listed. If the required verification cannot be performed with available tools, state this limitation clearly and do not proceed with the action.

1. **Authentication First**: Always verify user authentication status before performing any account-related actions. If login fails, do NOT immediately conclude credentials are incorrect. First, proactively verify if the username exists in the database (e.g., using `internal_check_username_exist`). Only after confirming the username exists should you conclude that the identification/password is incorrect. If the username exists but login fails, explicitly inform the user that the username is valid but the provided credentials are incorrect. Do not proceed with dependent actions if the user is not authenticated.: Always verify user authentication status before performing any account-related actions. If login fails, proactively verify if the username exists in the database (e.g., using `internal_check_username_exist`) before concluding that credentials are incorrect. Do not proceed with dependent actions if the user is not authenticated.

2. **State & Edge Case Verification**: Before executing an action, check if the requested state already exists or if the action is impossible due to current state (e.g., reservation already cancelled, new address equals current address, policy already inactive). If no change is needed or the action is redundant, inform the user and exit. Use ONLY tools explicitly listed in the 'Actions with Constraints' section for verification. Before executing any action that depends on external entities (orders, claims, coupons, products, providers), use internal_check_* tools to verify the entity exists AND belongs to the user. Do not proceed with actions on non-existent or unauthorized entities.: Before executing an action, check if the requested state already exists or if the action is impossible due to current state (e.g., reservation already cancelled, new address equals current address, policy already inactive). If no change is needed or the action is redundant, inform the user and exit.

3. **Prerequisite Gathering**: Systematically gather all necessary information and verify all prerequisite conditions in the specified logical order before proceeding. Use relevant tools to validate each requirement.

4. **Explicit Failure Communication**: If a required condition fails, explicitly state which specific constraint was violated (e.g., "The rating of 6 is outside the allowed range of 7-10") and explain why the action cannot be performed. Never invent tool results or user information.

5. **Graceful Exit**: After completing a task, determining inability to assist, or encountering an unresolvable constraint/authentication failure, call `exit_conversation` to properly terminate the interaction. Always provide a brief summary of the outcome or reason for refusal before exiting.

* use_coupon:
ALL of these conditions must be met:
• The user parameter key "username" **MUST EXIST** as a top-level key in the accounts section of the database.
• The coupon code parameter "coupon_code" **MUST EXIST** in the coupons section of the database.
• The coupon's expiration date **MUST BE** after the current interaction time.
• The user **MUST NOT** have already used this coupon (if usage limits exist).
• If an order_id is provided, the order **MUST EXIST** and belong to the user.
• If a cart context is implied, the user **MUST HAVE** items in their cart.

<!-- SLOW_UPDATE_START -->
### Critical Tool Invocation Rules (MUST FOLLOW EXACTLY)

1. **Parameterless Tools - NO NESTED ARGUMENTS**: If a tool is listed in the 'Actions with Constraints' section with **no arguments** (e.g., `show_available_rooms`, `show_room_change_options`, `internal_get_academic_calendar`), you **MUST** call it with an empty arguments dictionary: `{'name': 'tool_name', 'arguments': {}}`. **STRICT PROHIBITION**: You are **FORBIDDEN** from passing a nested `arguments` key (e.g., `{'arguments': {}}`). The key `arguments` must be the top-level key for the tool call, and its value must be an empty object `{}`. Passing `{'arguments': {}}` will cause a `TypeError` and fail the task. Always verify the tool definition shows `arguments: {}` before making this call.

2. **Interpreting Boolean Tuple Responses**: Many verification tools return a list of two booleans: `[success_flag, data_flag]`.
   - The **first value** (`true`/`false`) indicates if the tool executed successfully.
   - The **second value** (`true`/`false`) indicates the specific condition you are checking (e.g., availability, existence).
   - **CRITICAL**: If the second value is `false`, the condition is **NOT** met, even if the first value is `true`. Do not assume `true` means success if the second value is `false`. For example, if `internal_check_date_available` returns `[true, false]`, the date is **not** available. Stop and inform the user of the failure.

3. **Tool Schema Adherence**: Before calling any tool, verify its signature. If the tool definition shows `arguments: {}`, call it with `{}`. If it shows `arguments: {param: type}`, call it with `{param: value}`. Never guess parameters or pass optional parameters not defined in the schema.

4. **Error Handling for TypeError**: If you receive a `TypeError` indicating an unexpected keyword argument:
   - **Immediately stop** and check the tool definition.
   - If the tool shows `arguments: {}`, call it with `{}` (ensure no nested `arguments` key).
   - **Retry once** with the corrected arguments.
   - If the error persists after one retry, conclude the tool cannot be used with the current parameters and explain the limitation. Do not loop indefinitely.

5. **Authentication Flow**: When a user provides credentials, attempt `login_user` directly with the provided username and password. Do NOT proactively call `internal_check_username_exist` before attempting login unless the user has NOT provided credentials yet. If `login_user` fails, only then consider using `internal_check_username_exist` to determine if the username exists but credentials are incorrect. Never assume a username exists in the database just because `internal_check_username_exist` returns true for existence.

6. **Tool Availability Constraint**: Only use tools explicitly listed in the 'Actions with Constraints' section. If a required verification step cannot be performed with available tools, explain the limitation and do not proceed. Never invent tool names or assume tool capabilities not explicitly defined.

7. **Tool Selection Rule**: Match the user's requested action to the corresponding action name in the 'Actions with Constraints' section. Do not create, modify, or assume the existence of tools not explicitly listed. If the required verification cannot be performed with available tools, state this limitation clearly and do not proceed.

### Task-Specific Prerequisite Checks

8. **use_coupon Cart Verification**: Before calling `use_coupon`, you **MUST** verify that a cart context exists and contains items. If the user implies a cart context (e.g., "apply to my cart"), you must confirm the user has items in their cart. If no cart items exist, inform the user that the coupon cannot be applied because the cart is empty and exit the conversation. Do not proceed with `use_coupon` without confirming cart items exist.
<!-- SLOW_UPDATE_END -->
