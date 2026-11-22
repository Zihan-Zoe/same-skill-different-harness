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

## How To Find The Shortest Coverage Route

Treat the visible map as a graph where each edge stores both the next room and
the action needed to get there.

```text
graph[current_room] = [(neighbor_room, movement_action), ...]
```

Find the shortest route by searching over `(visited_rooms, current_room)` states:

1. Start with the current room marked as visited.
2. Put `(visited_rooms, current_room)` in a FIFO queue.
3. Pop the oldest state from the queue.
4. If all rooms are visited, reconstruct the action path that reached this
   state; this is the shortest coverage route.
5. Otherwise, try each movement edge from the current room. For each neighbor,
   add the neighbor to the visited set and enqueue the new state if it has not
   been seen before.
6. Store the parent state and action for every new state, so the route can be
   reconstructed when coverage is complete.

Follow only the first action of the reconstructed route, then recompute after
the next observation. If full state search is too hard, approximate it by moving
along the shortest path to the nearest unvisited room.
