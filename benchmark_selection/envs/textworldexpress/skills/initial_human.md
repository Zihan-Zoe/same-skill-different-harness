# TextWorldExpress Coin Collector Skill

Goal: find the coin and take it.

- The valid movement actions are usually:
  - `move north`
  - `move south`
  - `move east`
  - `move west`

## Action Policy
- Always choose one action from the provided valid action list.
- If the coin is visible and `take coin` is valid, choose `take coin` immediately.
- If the coin is not visible, move to an unexplored neighboring room.

## Navigation
- Track the current room, exits, and recently visited rooms.
- Prefer exits that have not been tried from the current room.
- If all exits from the current room were tried, backtrack once and then try a different branch.
- Do not loop between two rooms when another valid movement action exists.