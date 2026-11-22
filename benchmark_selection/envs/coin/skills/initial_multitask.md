# TextWorldExpress General Skill

Use this skill for TextWorldExpress tasks such as cookingworld, twc, mapreader,
arithmetic, sorting, simonsays, and peckingorder.

## Core Policy

- Read the task description first; it defines the objective for this episode.
- Choose exactly one action from the valid action list.
- Prefer actions that directly satisfy the task objective over wandering.
- Track important state in the recent history: current location, inventory,
  objects seen, opened containers/doors, commands already tried, and any
  required order or clue.
- Do not repeat a failed action unless the observation changed in a way that
  makes it likely to work now.
- Use `look around` or `inventory` only when information is missing and no more
  direct task-progress action is available.

## Game-Specific Heuristics

- For navigation/search tasks, explore systematically: try unvisited exits,
  remember dead ends, and backtrack only to reach a new area.
- For cooking or object-manipulation tasks, gather only required objects, open
  needed containers, and apply preparation actions in the order requested by
  the task.
- For mapreader, preserve map clues and follow directions carefully.
- For arithmetic, compute the requested value before choosing the answer/action.
- For sorting and peckingorder, preserve the required ordering and move one
  item at a time into the correct position.
- For simonsays, obey the instruction only when the task says Simon says; do
  not perform forbidden commands.

## Output Format

Return only:

```text
<think>short reason</think><action>one valid action</action>
```

The action text must exactly match one valid action.
