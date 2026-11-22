# TextWorldExpress Coin Collector Skill

## Environment Assumptions

- There are no distractor items.
- There are no doors.
- Inventory size is not limited.
- The only useful object is the coin.
- The valid movement actions are usually:
  - `move north`
  - `move south`
  - `move east`
  - `move west`

## Core Policy

1. If the current observation says the coin is here, immediately output:

```text
take coin
```

2. Otherwise, explore systematically.

3. Only choose movement actions that are valid in the current observation.

4. Prefer exits that have not been tried from the current room.

5. Remember:
   - which rooms have been visited
   - which exits have already been tried from each room
   - the path used to reach the current room

6. If all exits from the current room have already been tried, backtrack using the opposite direction of the previous move:

| Previous move | Backtrack action |
|---|---|
| `move north` | `move south` |
| `move south` | `move north` |
| `move east` | `move west` |
| `move west` | `move east` |

7. Do not repeat the same failed action.

8. Do not use unnecessary actions such as:
   - `look`
   - `inventory`
   - `open`
   - `drop`
   - `take` anything other than `take coin`

9. Continue exploring until the coin is found.

10. At every step, output exactly one valid action.



