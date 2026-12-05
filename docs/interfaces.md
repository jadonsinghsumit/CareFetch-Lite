# CareFetch Lite: Interfaces (Step 1)

This document is the **contract** between the parts of CareFetch Lite.
Steps 2, 3 and 4 are built at the same time, by different people, against
this contract. If everyone sticks to it, the parts fit together at the
Step 5 integration gate.

The code is the source of truth: `carefetch/schemas/`. The JSON files in
`schemas/` are generated from it (`python -m carefetch.schemas.export`).

## 1. The parts and how they talk

```
 person ──instruction──▶  Agent (Gemini, Step 3)  or  FSM baseline (Step 4)
                             │            ▲
                    ToolCall │            │ ToolResult
                             ▼            │
                         Validator (Step 3) ──rejected──┐
                             │                          │
                    ToolCall │ (only valid calls)       │
                             ▼                          │
                         Grid world (Step 2) ───────────┴──▶ ToolResult
                             
 Belief manager (Step 4): reads every ToolResult and updates the BeliefState.
 The agent sees the BeliefState in its prompt (B2, B3) or not at all (B1).
```

Rules:

1. The agent never touches the world directly. Every action is a `ToolCall`.
2. Invalid calls never reach the world. The validator answers them with a
   `ToolResult` whose `status` is `"rejected"`, and the agent can try again.
3. The world answers every call that reaches it with a `ToolResult`.
4. One tool call = one step. `step_number` starts at 0. An episode stops at
   `done` or after 25 steps.

## 2. Names

Every room, door and object has a name made of lowercase letters, digits and
underscores, starting with a letter: `kitchen`, `living_room`, `water_bottle`.
Names are unique across rooms, doors and objects.

Two names are reserved and can never be used for a room, door or object:

| Name    | Meaning                                  |
|---------|------------------------------------------|
| `human` | "with the person" (the place to deliver) |
| `robot` | "held by the robot" (used in beliefs)    |

## 3. The six tools

A tool call is a JSON object with `tool_name` and `arguments`:

```json
{"tool_name": "goto", "arguments": {"room_name": "kitchen"}}
```

Unknown tool names, missing arguments and extra arguments are all rejected by
the schema itself.

| Tool        | Arguments                              | Preconditions (checked by the validator)                  | Can fail in the world because…                 |
|-------------|----------------------------------------|-----------------------------------------------------------|------------------------------------------------|
| `goto`      | `room_name`                            | room exists                                               | no open path (blocked door)                    |
| `scan_room` | none                                   | none                                                      | never fails, but results are noisy             |
| `pick`      | `object_name`                          | object exists; robot holds nothing                        | object not in this room; grasp fails           |
| `place`     | `object_name`, `place_name`            | robot holds that object; place is a room or `human`; `human` only in `human_room`; a room only if the robot is in it | never fails                                    |
| `ask_human` | `question` (1–300 characters)          | none                                                      | never fails                                    |
| `done`      | `success` (true/false), `summary`      | none                                                      | never fails; ends the episode                  |

The robot can hold **one object at a time**.

Note: the validator only knows what the world tells it (which room the robot
is in, what it holds). It does **not** know where objects really are, so
"object is in this room" is a world check, not a validator check.

## 4. Tool results

Every call gets a `ToolResult` back:

| Field          | Meaning                                                              |
|----------------|----------------------------------------------------------------------|
| `step_number`  | Which step this was                                                  |
| `tool_name`    | The tool that was called                                             |
| `status`       | `success`, `failure` (world said no) or `rejected` (validator said no) |
| `message`      | Plain-English explanation for the agent                              |
| `robot_room`   | Room the robot is in after the call                                  |
| `held_object`  | Object the robot holds after the call, or `null`                     |
| `observations` | List of `{object_name, room_name, detected}`; filled by `scan_room`, and by `pick` when it learns the object is not there |
| `human_reply`  | The person's answer, only for `ask_human`                            |

`detected: false` means "the robot looked in this room and did not see the
object". That is evidence too, and B3 uses it.

## 5. Belief state

One `BeliefEntry` per object, held in a `BeliefState` together with the
variant name (`B1`, `B2` or `B3`) and the current step.

| Field            | Meaning                                                                 |
|------------------|-------------------------------------------------------------------------|
| `object_name`    | The object                                                              |
| `believed_place` | A room, `robot`, `human`, or `null` if unknown                          |
| `confidence`     | 0 to 1. Must be 0 when `believed_place` is `null`                       |
| `last_seen_step` | Step when last confirmed, or `null`                                     |
| `source`         | `scan`, `action_result`, `human`, `prior` or `prediction`               |
| `validity`       | `valid`, `stale` or `contradicted`                                      |
| `expected_place` | Predict-and-verify: where the agent expects the object after its action |
| `verified`       | `true`/`false` once the expectation is checked, `null` before           |

How the variants use it (rules are built in Step 4):

* **B1, no memory:** entries are always empty (the schema enforces this).
* **B2, basic memory:** last place seen, confidence 1.0, never doubted.
* **B3, uncertainty-aware:** Bayes update from scan hits and misses,
  confidence decays with age, contradictions set `validity`, and every action
  is predicted and then verified. A failed check makes the agent look again
  instead of trusting old memory.

## 6. World configuration

A `WorldConfig` describes one apartment. See `configs/example_world.json`
(5 rooms, 6 objects, 4 doors). Columns (x) grow to the right and rows (y)
grow downward, both starting at 0.

* A **room** is a rectangle: `top_left`, `width`, `height`.
* Every cell outside a room is a **wall**.
* A **door** is one wall cell touching both of its rooms (up, down, left or
  right). `is_open: false` blocks it.
* Every room must be reachable through doors.
* `perception`: `detection_probability` (see an object that is there) and
  `false_positive_probability` (report one that is not).
* `manipulation`: `grasp_success_probability`.
* `seed`: the same seed and config must always give the same episode.

### Failure injectors (experiment E2)

Each injector fires once, at `trigger_step`.

| `failure_type`      | `target_name` | `destination_room`        | Effect                                      |
|---------------------|---------------|---------------------------|---------------------------------------------|
| `object_moved`      | object        | required: where it goes   | Object silently moves                       |
| `door_blocked`      | door          | not used                  | Door closes                                 |
| `failed_pick`       | object        | not used                  | The next `pick` of that object fails        |
| `false_observation` | object        | required: wrong room      | The next scan **of that room** wrongly reports it there |

## 7. Changing the contract

The point of Step 1 is that these schemas stay **frozen**. If you really have
to change one:

1. Tell the team first: it affects everyone's step.
2. Prefer **adding** an optional field over renaming or removing one.
3. Change the model in `carefetch/schemas/`, run
   `python -m carefetch.schemas.export`, update this file, and run `pytest`.

## 8. Step 2 implementation

The shared schemas above are unchanged. The executable world is now in
`carefetch/world/`. See [world handoff](world.md) for `ApartmentWorld`,
`PublicState`, accepted calls versus recorded validator rejections, step timing,
injector semantics, reset behavior and runnable samples. The Step 3 runtime
validator remains separate work.
