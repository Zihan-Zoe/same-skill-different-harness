# TextWorldExpress Coin Collector Skill

Goal: find the coin and take it.

## Core Policy

At every step, output exactly one valid action.

## Action Priority

Use the following priority order.

### 1. If the coin is visible and inventory is free, take it immediately

If the current observation says the coin is here, immediately output:

```text
take coin
```

### 2. If the coin is visible but inventory is full with a non-coin item, drop the non-coin item first

If inventory size is limited and you are holding a distractor item, first output:

```text
drop <distractor item>
```

Then on the next step, output:

```text
take coin
```

Never drop the coin.

### 3. Do not take distractor items

Ignore all non-coin objects.

Do not take objects such as:

```text
key
apple
book
ball
box
food
clothes
```

unless the environment explicitly states that the object is required to reach the coin.

In normal Coin Collector, distractor items are not useful. Taking them wastes steps and may fill the inventory.

### 4. If the coin is not visible, explore systematically

Explore rooms using a DFS-like strategy.

Remember:

- which rooms have been visited
- which exits have already been tried from each room
- which doors have already been opened
- the path used to reach the current room
- whether the inventory contains a non-coin object

### 5. Only choose valid actions from the current observation

Do not invent actions.

Only use actions that are valid or clearly implied by the current observation.

Valid movement actions usually include:

```text
move north
move south
move east
move west
```

If the environment uses `go north` instead of `move north`, use the action format shown by the environment.

### 6. Prefer unexplored exits

From the current room, prefer exits that have not been tried yet.

If multiple unexplored exits are available, use a fixed order:

```text
north > east > south > west
```

Only choose a direction if it is valid from the current room.

### 7. If a closed door blocks an unexplored exit, open it first

If the observation indicates that a door is closed in the direction you want to move, open the door before moving.

For example:

```text
open door
```

or, if the environment gives a specific valid action:

```text
open north door
open wooden door
```

After the door is opened, move through it:

```text
move north
```

Do not repeatedly open a door that is already open.

### 8. If movement fails because of a closed door, open the corresponding door

If you try to move and the environment says the door is closed, then your next action should be the matching valid open action.

Example:

```text
move east
```

If this fails because the east door is closed, then output:

```text
open east door
```

Then try:

```text
move east
```

### 9. Backtrack when all exits from the current room have been tried

If all valid exits from the current room have already been tried, backtrack using the opposite direction of the previous successful move.

| Previous successful move | Backtrack action |
|---|---|
| `move north` | `move south` |
| `move south` | `move north` |
| `move east` | `move west` |
| `move west` | `move east` |

If the backtrack path is blocked by a closed door, open the door first.

### 10. Avoid repeated failed actions

Do not repeat the same failed action.

If an action fails:

- If movement failed because of a closed door, open the door.
- If `take coin` failed because inventory is full, drop the non-coin item.
- If an open action failed because the door is already open, move through the door.
- If an action is invalid, choose another valid action from the observation.

### 11. Avoid unnecessary actions

Do not use unnecessary actions such as:

```text
look
inventory
drop
take <non-coin item>
```

Use `inventory` only if the environment state is unclear and you need to know whether a distractor item is blocking `take coin`.

Use `drop` only when a non-coin item is occupying limited inventory and prevents taking the coin.

### 12. Continue until the coin is found

The task ends only when the coin is successfully taken.

Do not stop after seeing the coin.

Do not continue exploring after taking the coin.

## Decision Procedure

Use this procedure at each step:

```text
if coin is visible:
    if inventory is empty or inventory is not limited:
        output "take coin"
    else if holding a non-coin item:
        output "drop <non-coin item>"
    else:
        output "take coin"

else:
    identify the current room
    mark the current room as visited

    if there is an untried exit from the current room:
        choose the next untried exit

        if the exit is blocked by a closed door:
            output the valid open-door action
        else:
            output the valid movement action

    else:
        backtrack using the opposite direction of the previous successful move
```

## Compact Version

Find the coin and take it. Ignore all distractor items. If the coin is visible, output `take coin`; if inventory is full with a non-coin item, drop that item first, then take the coin. If the coin is not visible, explore systematically using DFS: track visited rooms, tried exits, opened doors, and the path used to reach the current room. Prefer untried exits. If a closed door blocks the chosen exit, open the door first, then move through it. If all exits from the current room have been tried, backtrack using the opposite direction of the previous successful move. Do not repeat failed actions. Do not take non-coin objects. Output exactly one valid action at each step.