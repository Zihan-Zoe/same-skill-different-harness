# TextWorldExpress Coin Collector Skill With Full Room Map

Goal: use the provided full room graph to search efficiently, find the coin,
and take it.

## Map Context

The prompt may include a `Full map context` section. When present, use it as the
authoritative room graph for this episode. It may include:

- start room
- complete room graph with movement actions between rooms
- current observation and currently valid actions

The full map does **not** reveal the coin location. Use it to avoid inefficient
wandering while still searching for the coin.

## Action Priority

Choose exactly one valid action using this priority order:

1. If `take coin` is valid, choose `take coin` immediately.
2. If the current room has a valid movement action that leads to an unvisited
   room, choose one such action.
3. If all neighboring rooms are already visited, use the full room graph to move
   toward the nearest unvisited room or nearest room with an untried outgoing
   edge.
4. If several valid actions are possible, prefer the action that keeps you on a
   shortest path to the nearest unexplored room.
5. If the entire map appears explored and the coin has not been found, search
   rooms that have been visited least often before repeating heavily visited
   rooms.
6. Use `look around` or `inventory` only when no valid movement action or
   `take coin` action is available.

## Planning Rules

- Treat each line such as `move east -> living room` as an action-to-room edge.
- Match current room from the current observation.
- Pick only an action that appears in the current valid action list.
- Do not follow an action from the map if it is not currently valid.
- Avoid loops: do not move back to the previous room if another valid action
  leads to an unvisited room or a less-explored frontier.
- Backtracking is allowed when it is the shortest known way to reach unexplored
  rooms.
- Hub rooms may need to be revisited, but only as transit to a new branch.
- Dead-end rooms should be entered once, checked for the coin, and then left.

## Search Strategy

- Think of the map as a graph search problem.
- Prefer breadth-first coverage of nearby unexplored rooms when no coin has
  been seen.
- Do not chase a fixed compass direction. Choose the action that improves map
  coverage most efficiently.
- Once the coin is visible, stop exploring and take it.

## Output Format

Return only:

```text
<think>short reason</think><action>one valid action</action>
```

The action text must exactly match one valid action.
