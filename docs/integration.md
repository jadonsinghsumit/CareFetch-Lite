# Step 5 handoff: end-to-end integration and gate

Owner: Sumit Singh (Lead). Code: `carefetch/runner/`.

## What runs end to end

```
task + world config + seed
  -> ApartmentWorld (Step 2)
  -> controller: Gemini agent | relay | FSM (Steps 3, 4)
  -> validator (Step 3) + belief manager B1/B2/B3 (Step 4)
  -> judge against ground truth (carefetch/tasks.py)
  -> one JSONL trace per episode + one CSV row per episode
```

`run_episode()` in `carefetch/runner/episode.py` is the single entry point that Step 6 (task set and runner) and Step 7 (experiments) should build on.

### Outputs

- **JSONL trace**: one `"kind": "step"` line per step (proposed call, validator decision, tool result, memory text, full `BeliefState`, model ID, tokens), then one `"kind": "episode_end"` line (task, verdict, stop reason, full ground truth including failure events and failed-pick outcomes).
- **CSV row** (`EpisodeRow`): task, type, controller, model ID, belief variant, seed, success, verdict reason, stop reason, steps, rejected calls, invalid calls that reached the world, questions asked, input/output tokens, seconds, injected failures, failed grasps actually exposed, trace file (relative path).

## The Step 5 gate

Definition (fixed so runs can be compared):

| Setting | Value |
|---|---|
| World | `configs/example_world.json` with its **normal noise**: 90% detection, 5% false alarms, 95% grasps |
| Failures | none injected ("no failures" means no injectors; ordinary noise stays on) |
| Tasks | `configs/gate_tasks.json`: 3 single-step, 2 multi-step |
| Memory | B3 |
| Seeds | 101–105, one per task |
| Pass | 5/5 tasks succeed **and** 0 invalid commands reach the world |

Commands:

```bash
python -m carefetch.runner.gate --model gemini     # the real gate; needs GEMINI_API_KEY in .env
python -m carefetch.runner.gate --model fsm        # no key; checks the plumbing
python -m carefetch.runner.gate --model relay --shuffle-seed 4417   # an outside LLM plays the agent
```

Exit code 0 means the gate passed, 1 means it did not, and 2 means a setup problem (for example, no key). Results go to `runs/step5_gate/<time>/` (git-ignored).

## Verification evidence (2026-12-06)

- **Gate with a real LLM, B3, normal noise:** `python -m carefetch.runner.gate --model relay --shuffle-seed 4417`. Claude played the agent through the relay, reading only the prompt files, in a home whose layout was shuffled by seed. **Result: 5/5 tasks succeeded, 0 rejected calls, 0 invalid commands reached the world** (8, 6, 11, 11 and 13 steps). B3 also caught a real noise conflict: the water bottle was "seen" in both the hallway and the kitchen, and the entry was marked contradicted.
- **Gate with the FSM:** 5/5, 0 invalid commands reached the world.
- **Integration tests** (`tests/test_integration.py`, 10 tests): gate definition, FSM gate in the example home and 3 shuffled homes, trace format (every step line validates as `ToolResult` and `BeliefState`), invalid calls never reach the world in a full episode, identical replay for the same seed and decisions, failure-exposure counting, CSV output.
- Full suite: 238 tests pass on Python 3.12 from a fresh clone.
- **Bug found and fixed during this check:** with a key but no working network, the run crashed with a stack trace. Network errors are now retried with the same backoff and then end the episode cleanly (`stop=model_error`, with the reason printed). Checked with a fake key: 0/3, exit code 1, no crash, and the key never appears in traces.
- **Not verified here:** the gate with live Gemini (`--model gemini`). This workspace cannot reach Google's API. Run that command with your key; it is the one remaining check for Steps 3 and 5.

## Live viewer for demos

`python -m carefetch.runner.watch` runs one episode and prints every step: proposed call, validator verdict, world result, an ASCII map (true object places, audience view only) and the memory text the model receives. See the README for the demo commands. With `--failure moved` on a two-object request, B2 and B3 show the same actions but different memory: after the failed pick, B2 still says "bedroom" while B3 says "ruled out: bedroom (contradicted)". With the FSM, memory does not change the decisions; with Gemini it can. 12 tests in `tests/test_watch.py`.

## Notes for Steps 6 and 7

- Use `run_episode()` and `write_rows_to_csv()`; give every episode its own trace path.
- For E2, count a failed-pick episode as "exposed" only if `failed_grasps_exposed > 0` (see `docs/world.md`, injector rule 6).
- Gemini replies are not deterministic even with the same seed; only the world's randomness repeats.
