# Step 4 handoff: belief manager (B1/B2/B3) and FSM baseline

Owner: Sumit Singh (Lead). Code: `carefetch/belief/` and `carefetch/baselines/`.

## Belief variants

All three plug into the agent loop as `belief_tracker=BeliefManager(variant, config)`. The agent and prompt are identical; only the memory block differs.

| Variant | Keeps | Uses misses? | Doubts itself? |
|---|---|---|---|
| B1 | Nothing | – | – |
| B2 | Last room each object was seen or put, confidence 1.0 | No | Never |
| B3 | A probability for every room, per object | Yes | Yes: decay, contradictions, predict-and-verify |

Example after the glasses were secretly moved and the robot rescanned the bedroom:

```
B2: - glasses: bedroom (last seen at step 1)
B3: - glasses: unknown (contradicted)
    Check again before relying on memory: expected glasses at bedroom, but the scan of bedroom did not see it.
```

## B3 update rules (`carefetch/belief/update_rules.py`)

1. **Fuse (Bayes):** after a scan of room R, each room's probability is multiplied by how likely that scan result would be if the object were there (hit rate 0.9 / false-alarm rate 0.05 in the example config), then normalised. A failed pick ("not in this room") sets that room to 0. A failed grasp proves the object is here.
2. **Age:** every step, each distribution is blended toward uniform: `kept = exp(-0.05 × steps)`. A sure belief falls to about 0.78 after 5 steps. Entries not confirmed for 8 steps are `stale`.
3. **Contradiction:** if the room we believed with confidence ≥ 0.5 drops below 0.5 after new evidence, the entry becomes `contradicted` until a fresh sighting confirms it.
4. **Predict and verify:** before `pick`/`place`/`scan_room`, B3 records `expected_place`; afterwards it sets `verified` true or false. A failed check adds a "Check again" line to the memory text, which tells the agent to re-observe instead of trusting old memory.

Below 0.5, B3 reports the object as `unknown` and lists rooms below 0.05 as "ruled out".

Settings live in `BeliefSettings` (decay 0.05, threshold 0.5, stale after 8 steps). These were chosen so B3 behaves visibly differently from B2; Step 7 may tune them, but must report it.

## FSM baseline (`carefetch/baselines/fsm.py`)

A hand-written state machine (ASK_WHICH_OBJECT → SEARCH → PICK → DELIVER → FINISHED) that plugs into the agent loop as a model adapter, so it uses the same validator, world and traces. It finds objects by name and synonyms ("pills" → medicine), searches rooms it has not checked first, retries grasps up to 3 times, makes two search passes, and asks the person once if no object is named.

## Verification evidence (2026-12-06)

- **One test per update rule (gate):** `tests/test_belief_update_rules.py`, 12 tests, including Bayes values worked out by hand and the decay formula.
- **Belief manager in episodes:** `tests/test_belief_manager.py`, 15 tests: B1 empty, B2 never doubts, each B3 rule triggered by real world failures, memory text reaching the model through the agent loop, and the schema always valid over 180 random noisy episodes.
- **FSM (gate):** `tests/test_fsm.py`, 24 tests: all 6 single-step and both multi-step tasks in the example home, in 20 shuffled homes, with normal noise (≥ 90/100), ambiguous and infeasible requests, failure recovery and a blocked door.
- **Wider FSM sweep** (not in the test suite, to keep it fast): 8 tasks × 200 shuffled homes. Noise-free: 1600/1600 solved. With normal noise: 1539/1600 (96%); the misses are mostly three-object tasks running out of the 25 steps after noisy scans. 0 invalid calls reached the world.
- While testing, the FSM first re-searched rooms it had already checked and failed one three-object task; the search order was fixed before merging.
