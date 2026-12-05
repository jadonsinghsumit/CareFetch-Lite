# Step 2: grid-world handoff

Owner: Sumit Chaurasia. Step 2 is implemented and passes its scripted-episode and unit-test checks. No shared Python or JSON schemas were changed. The runtime uses Python and NumPy; no API key or LLM is needed.

## Run it

From the repo root, after the setup in [runbook.md](runbook.md):

```bash
python -m pytest -q
python -m carefetch.world.sample
python -m carefetch.world.sample --scenario moved --trace
```

The sample command runs five checked scripts. `--trace` prints JSON containing tool results and a separate ground-truth snapshot. That snapshot is for developers/evaluation; never send it to the agent. These scripts use predetermined actions, including where to search after a move. They demonstrate the world behavior, not autonomous planning or learned recovery.

Samples intentionally set detection/grasp probability to 1 and false positives to 0 to isolate each injected failure. They leave `configs/example_world.json` unchanged. Ordinary probabilistic behavior is tested separately.

| Sample | Expected result | Verified actions |
|---|---|---|
| `fetch` | Glasses delivered to `human` | 6 |
| `moved` | Glasses move before the bedroom scan; bedroom pick fails; script fetches from kitchen and delivers | 9 |
| `blocked` | Bedroom navigation fails without movement; script ends with `done(success=False)` | 2 |
| `failed_pick` | First target pick fails; retry succeeds; delivery completes | 7 |
| `false_observation` | Scan falsely reports glasses in living room; pick gives negative evidence; script fetches from bedroom | 8 |

## Which file should I run?

Run `python -m carefetch.world.sample` from the repository root with your Python
3.12+ environment active. Python loads the apartment, runs all five scripts,
checks their outcomes, prints five `PASS` lines, and exits. It does
not open a window, ask for input, call Gemini or save a results file.

Use `--scenario moved` to run only the moved-object script. Add `--trace` to
print its action results and developer ground truth as JSON. A failed check
raises an error and exits with a nonzero status.

`apartment.py` and `navigation.py` are supporting modules. Run the sample using
`-m`, rather than running those files directly. Importing the modules only
defines the classes and functions; it does not start an episode.

| File | Reading order |
|---|---|
| `carefetch/world/sample.py` | Configuration, scripted actions and outcome checks, then terminal entry point |
| `carefetch/world/apartment.py` | Setup/reset, public/debug state, action execution, validation/step accounting, scheduled failures, perception/navigation cells |
| `carefetch/world/navigation.py` | A* search and shortest-path reconstruction |

## API for the Lead

```python
from pathlib import Path
from carefetch.schemas.tools import TOOL_CALL_ADAPTER
from carefetch.schemas.world import WorldConfig
from carefetch.world import ApartmentWorld

config = WorldConfig.model_validate_json(
    Path("configs/example_world.json").read_text()
)
world = ApartmentWorld(config, human_reply=lambda question: "The glasses, please.")
call = TOOL_CALL_ADAPTER.validate_python(
    {"tool_name": "goto", "arguments": {"room_name": "bedroom"}}
)
result = world.step(call)
print(result.model_dump())
```

| API | Meaning |
|---|---|
| `ApartmentWorld(config, human_reply=None)` | Copy/revalidate the config and initialize an episode |
| `world.public_state` | Immutable snapshot: `robot_room`, `held_object`, `step_number` (next call index), `terminated` |
| `world.step(call)` | Execute one schema-valid, precondition-checked `ToolCall`; return existing `ToolResult` |
| `world.record_rejection(tool_name, message)` | Count a call the Step 3 validator already rejected; return `ToolResult(status="rejected")` without executing that tool |
| `world.reset()` | Restore original configuration, state, injectors, counters and random stream; return public state |
| `world.debug_snapshot()` | Copy of true locations, doors, robot cell, last path, stop reason, fired events, failed-pick outcomes and pending injections; tests/evaluator/UI only |

### Validation boundary

Step 3 still owns the agent-facing validator. It must check the schema, tool whitelist and public preconditions before invoking `step()`. Use static room/object names and `public_state`; do not inspect true object locations to validate a pick. For rejected input, call `record_rejection()` exactly once instead of `step()` so the shared step clock still advances.

`step()` repeats structural and public precondition checks defensively for scripted callers. A precondition violation raises `ValueError` before time, injectors or state advance. Schema violations raise Pydantic `ValidationError`. These are caller/integration errors, not simulated world failures. Catch them at the validator boundary and record one rejection. Unknown object location is different: picking a known but absent object reaches the world and returns `failure` plus `detected=False` in the current room, without revealing its real location.

Calls after termination raise `RuntimeError`; they do not consume time. `reset()` begins a fresh episode. There is no implemented Gemini validator, belief manager, FSM or full integration runner yet.

## World behavior

- `goto` uses A* on floor cells and open door cells, with four-connected movement and Manhattan distance. Closed doors and non-floor cells are blocked. The whole route consumes one tool step. If no route exists, the robot stays put. A successful route is available as `last_path` in the debug snapshot until the next call.
- `scan_room` returns one observation per configured object, in configuration order, all referring to the current room. Presence uses `detection_probability`; absence uses `false_positive_probability`. Both hits and misses are returned, so B3 can later use negative evidence. Scanning does not reveal true locations.
- `pick` succeeds only for an object actually in this room and a successful grasp draw (unless a forced failure applies). A failed grasp leaves the object in place. The robot holds at most one object. Held objects have true place `robot`.
- `place` puts the held object in the current room or at `human` when the robot is in `human_room`. True place `human` means delivered. Delivered objects are no longer room-floor objects available for another pick.
- `ask_human` uses the supplied question-to-string callback. Its default answer is `"I don't know."`. Supply a deterministic, non-throwing callback for repeatable runs. The callback only receives the question. A callback implementation error is outside simulated world failure handling.
- `done` ends the episode and returns the supplied summary. Tool status `success` means the finish command executed; it does not prove the requested task succeeded. The future evaluator must check actual delivery/refusal/clarification separately.
- Results are numbered 0 through 24. Accepted calls and recorded rejections both consume one step. After 25 calls, the world ends with debug `stop_reason="step_limit"`; `done` ends with `stop_reason="done"`, including when it is the 25th call.

## Explicit implementation choices

The PDFs and existing schemas leave the following details open. These choices make Step 2 callable without changing the frozen schemas; the Lead should use them during integration.

1. The robot starts at the top-left floor cell of `robot_start_room`. Each `goto` ends at the target room's top-left floor cell. Objects are located at room level, so picks require the same room, not an additional object coordinate. Same-room movement may return a one-cell path.
2. A* resolves ties deterministically using heap ordering and a fixed neighbor order. Movement is atomic within a tool step; failures cannot occur halfway along a route.
3. Injectors scheduled for step N fire before the accepted action or recorded rejection at N. Multiple injectors at the same step run in configuration order. They fire once per episode. Even rejected calls advance episode time and may trigger scheduled world events; the rejected command itself never executes.
4. `object_moved` relocates a floor object immediately. If it is already held or delivered, the injector is consumed and recorded as `skipped_held_or_delivered`; possession is preserved. Experiments must not count such an event as successful failure exposure.
5. `door_blocked` closes the named door for the rest of the episode. There is no door-opening tool. If a room has no other route, a safe failure is expected; every injected task is not guaranteed recoverable.
6. `failed_pick` arms the next accepted pick of that object, even if it is attempted later. The armed failure is consumed by that attempt, including when the object is absent. Picks of other objects do not consume it. Repeated injectors queue multiple failed attempts. Each time an armed failure is used up, `debug_snapshot()["failed_pick_outcomes"]` records whether it really caused a failed grasp (`grasp_failed`) or was wasted on a room without the object (`used_up_object_absent`). E2 should count only `grasp_failed` as exposure to a failed grasp.
7. `false_observation` forces a positive observation for the target on the next scan **of `destination_room`**. Scans elsewhere leave it pending. It changes neither object location nor pick behavior and is consumed once; repeated injectors queue. If the object truly is there by then, the override is not a false reading. Evaluation must check exposure using ground truth.
8. A fresh NumPy generator belongs to each episode. Random draws use configuration order; a forced sighting overrides the ordinary scan draw. Forced/absent picks do not draw a grasp sample. Signed config seeds are mapped modulo `2**64`. Replay requires the same config, actions and human replies; record the NumPy version for experiments. This does not promise deterministic Gemini outputs.
9. Closed doors take precedence if a supplied configuration places multiple doors at the same cell. Structural config connectivity already allows closed doors; runtime A* decides actual reachability.

The mutable caller config and returned diagnostic dictionaries cannot change the running world. Reset restores the copied initial config, not subsequent edits to the caller's config. Do not give the agent the original config's object placements or failure schedule: those are ground truth too.

## Verification evidence

Verified on Python 3.12.11, NumPy 2.5.5, Pydantic 2.14.4 and pytest 9.2.0:

```text
python -m pytest -q
100 passed

python -m carefetch.world.sample
PASS fetch: 6 steps
PASS moved: 9 steps
PASS blocked: 2 steps
PASS failed_pick: 7 steps
PASS false_observation: 8 steps
```

The 100 tests comprise the original 56 schema checks and 44 Step 2 cases. They cover:

- A* against an independent breadth-first shortest-path oracle, including obstacles/disconnected regions; all 25 room pairs with open doors and again with the bedroom door closed.
- Delivery of all six objects, room placement, possession rules, absent picks, zero/one probability limits, and human replies.
- All four injectors, timing/order, pending effects, one-time consumption and held/delivered object handling.
- Full replay after reset/new world, config/snapshot isolation, exact step limits and done behavior.
- Noise rates over 2,000 seeded trials: detection 1597/2000 (79.85%) for configured 80%; false positives 379/2000 (18.95%) for configured 20%; grasp success 1400/2000 (70%) for configured 70%. These are world checks, not E1/E2 results.

A separate manual scripted check with the unmodified example config (seed 42, detection .9, false positives .05, grasp .95) delivered each of the six objects in its own episode, each in six steps with one pick attempt. Those known-location scripts test execution; they do not test autonomous object search.

Step 2's documented gate is satisfied: scripted episodes run without an LLM and tests pass. Step 5's B3 integration gate has not been attempted and cannot pass until Steps 3 and 4 exist. No E1/E2 experiments have been run.
