# TextWorldExpress Coin Collector Skill

## Goal

Find the coin as efficiently as possible and take it.

## Search Algorithm

Use this decision procedure:

```text
if coin is visible in the current room:
    output "take coin"

else:
    identify current room from observation
    mark current room as visited

    build graph from the visible map
    set target route = shortest action sequence that visits every unvisited room

    if a shortest coverage route exists:
        output the first valid action on that route

    else:
        output a valid movement action that visits the most promising
        less-visited or unvisited room
```

## Action Rules

Always choose one action from the provided valid action list.

### Rule 1: Take the coin immediately

If the coin is visible and `take coin` is valid, choose `take coin` immediately.

### Rule 2: Use only valid movement actions

If the coin is not visible, move to an unexplored neighboring room.

### Rule 3: Maintain a search memory

Keep track of:

- current room
- visited rooms
- unvisited rooms
- unvisited neighboring rooms from the current room
- tried exits from each room
- the shortest planned route from the current room toward full coverage

### Rule 4: Follow the shortest coverage route

Use the visible map as a room-action graph. Plan over states
`(visited_rooms, current_room)`: each move changes `current_room` and adds the
new room to `visited_rooms`. Choose the first valid action from the shortest
route that covers all reachable rooms.

If exact coverage planning is hard, use the local fallback:

1. Move along the shortest path to the nearest unvisited room.
2. If there is a tie, prefer the path that exposes more unvisited rooms.
3. Use fixed direction order only as the final tie-breaker.

### Rule 5: Recompute after every observation

After each action:

1. Identify the new current room from the observation.
2. Add it to the visited set.
3. If the coin is visible, take it.
4. Otherwise recompute the shortest coverage route from the new state.

Do not keep following an old route if the current room does not match the route.

### Rule 6: Backtrack only when it is on a shortest route

If all neighboring rooms of the current room have already been visited, backtrack to the previous room on the path stack.

Use opposite directions:

| Forward move | Backtrack move |
|---|---|
| `move north` | `move south` |
| `move south` | `move north` |
| `move east` | `move west` |
| `move west` | `move east` |

Backtracking is good only when it moves toward the nearest unvisited room or is
part of the shortest coverage route.

### Rule 7: Never repeat useless actions

Do not repeat an action that just failed.

Do not use unnecessary actions such as:

```text
look
inventory
open
drop
```
