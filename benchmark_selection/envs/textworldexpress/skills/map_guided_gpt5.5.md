# Skill: Map-Guided Exploration When Coin Location Is Unknown

## Task Setting

Use this skill for TextWorldExpress-style coin search tasks where:

- The map/topology is visible.
- The coin location is not shown on the map.
- The agent must explore rooms until it finds the coin.
- Once the coin is visible in the current observation, the agent should take it immediately.

Example setting:

```python
gameParams = "numLocations=11,numDistractorItems=0,includeDoors=0,limitInventorySize=0"
```

## Goal

Find the coin as efficiently as possible and take it.

## Key Idea

Because the map is visible but the coin location is unknown, treat the problem as **coverage search**:

1. Parse the map into rooms and connections.
2. Start from the current room.
3. Visit every reachable room systematically.
4. Stop immediately once the coin is observed.
5. Avoid random walking and repeated loops.

The best default strategy is **map-guided depth-first search (DFS)** with backtracking.

## Action Rules

At every step, output exactly one valid action.

### Rule 1: Take the coin immediately

If the current observation contains the coin, output:

```text
take coin
```

Do not continue exploring after seeing the coin.

### Rule 2: Use only valid movement actions

If the coin is not visible, move only through exits that are valid from the current room.

Common movement actions are:

```text
move north
move south
move east
move west
```

If the environment uses `go north` instead of `move north`, use the valid action format shown by the environment.

### Rule 3: Maintain a search memory

Keep track of:

- current room
- visited rooms
- unvisited neighboring rooms
- tried exits from each room
- path stack used for backtracking

### Rule 4: Prefer unvisited rooms

From the current room:

1. Look at all connected neighboring rooms from the map.
2. Choose a neighboring room that has not been visited.
3. Move toward that room using the corresponding direction.

This expands the searched area and avoids loops.

### Rule 5: Backtrack only when needed

If all neighboring rooms of the current room have already been visited, backtrack to the previous room on the path stack.

Use opposite directions:

| Forward move | Backtrack move |
|---|---|
| `move north` | `move south` |
| `move south` | `move north` |
| `move east` | `move west` |
| `move west` | `move east` |

### Rule 6: Never repeat useless actions

Do not repeat an action that just failed.

Do not use unnecessary actions such as:

```text
look
inventory
open
drop
```

unless the environment explicitly requires them.

For the no-door, no-distractor setting, never use:

```text
open
drop
inventory
```

### Rule 7: Do not take non-coin objects

If distractor items are absent, this should not matter.

If distractor items appear, ignore them. Only `take coin` is useful.

## Search Algorithm

Use this decision procedure:

```text
if coin is visible in the current room:
    output "take coin"

else:
    identify current room from observation
    mark current room as visited

    if there is an unvisited neighboring room:
        choose one unvisited neighbor
        push current room onto the path stack
        move toward that neighbor

    else:
        backtrack to the previous room on the path stack
```

## Exploration Order

When multiple unvisited exits are available, use a fixed order to stay consistent:

```text
north > east > south > west
```

Only choose a direction if it is valid from the current room.

This fixed order makes behavior reproducible and reduces indecision.

## Compact Model Instruction

You are searching for a coin. The map is visible, but the coin location is unknown. Use the map to systematically visit every reachable room. If the coin is visible, immediately output `take coin`. Otherwise, mark the current room as visited, choose an unvisited neighboring room if possible, and move there using a valid direction. If all neighboring rooms are already visited, backtrack along the path you came from. Avoid random walking, repeated failed actions, `look`, `inventory`, `open`, and `drop`. Output exactly one valid action at each step.

## Why This Skill Works

Since the coin location is hidden, the agent cannot directly plan a shortest path to the coin. The optimal reliable strategy is therefore to minimize repeated exploration. Map-guided DFS guarantees that every reachable room will eventually be checked while avoiding random loops.
