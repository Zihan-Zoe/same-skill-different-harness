# TextWorldExpress Coin Collector Skill

Goal: find the coin and take it.

## Action Policy
- Always choose one action from the provided valid action list.
- If the coin is visible and `take coin` is valid, choose `take coin` immediately.
- If the coin is not visible, move to an unexplored neighboring room.
- Avoid repeating the same movement direction if it led back to a recently visited room.
- Use `look around` only when it is the only reasonable valid action or when the observation is ambiguous.

## Navigation
- Track the current room, exits, and recently visited rooms.
- Prefer exits that have not been tried from the current room.
- If all exits from the current room were tried, backtrack once and then try a different branch.
- Do not loop between two rooms when another valid movement action exists.

## Output Format
- Return `<think>short reason</think><action>valid action</action>`.
- The text inside `<action>` must exactly match one valid action.
