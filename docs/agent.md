# Step 3 handoff: the Gemini agent and validator

Owner: Sumit Singh (Lead). Code: `carefetch/agent/`.

## How one episode runs

```
instruction ──▶ TaskAgent ──▶ ModelAdapter (Gemini / relay / scripted)
                   │                │ proposes one tool call
                   │                ▼
                   │          ToolCallValidator ──rejected──▶ world.record_rejection()
                   │                │ accepted
                   │                ▼
                   │          ApartmentWorld.step()  ──▶ ToolResult
                   │                │
                   └──── BeliefTracker.after_action() ◀┘   (Step 4 plugs in here)
                                    │
                 result + memory text + steps left ──▶ back to the model
```

Stops at `done`, 25 steps, the token budget (default 80,000 tokens per episode), or a model error after retries.

## Files

| File | What it does |
|---|---|
| `validator.py` | Whitelist, schema and precondition checks. Uses only room/object names and `public_state`, never true object locations. |
| `model_adapter.py` | `ModelAdapter` interface, `ModelTurn` (tool call + model ID + tokens), `ScriptedModelAdapter` for tests. |
| `gemini_adapter.py` | Gemini through `google-genai`: function declarations from our schemas, mode `ANY` (always a tool call), history kept exactly as returned (thought signatures), retries on 429/5xx and on network errors with backoff 2, 4, 8, 16, 32 s. |
| `relay_adapter.py` | Passes each turn through files so any outside model can play the agent. Used to test with a real LLM where Gemini is unreachable. |
| `settings.py` | Reads `GEMINI_API_KEY` and `GEMINI_MODEL` from the environment or `.env`. Never prints the key. |
| `prompts.py` | System instruction and first message. Same for every belief variant; only the memory block changes. |
| `task_agent.py` | The loop, step records for JSONL traces, and the `BeliefTracker` interface. |
| `check_agent.py` | Step 3 gate command. |
| `../tasks.py` | Task definitions and the ground-truth judge (shared with Steps 5–7). |

## Choices made (open to team discussion)

- **Default model:** `gemini-3.8-flash`, the model Google's changelog recommended for new projects on 2026-12-05. The plan's `gemini-4-hydrogen` could not be verified. Override with `GEMINI_MODEL=...` in `.env`.
- **One tool call per turn.** If Gemini returns several, the first runs and the others get a "not run" reply.
- **A reply with no tool call** is recorded as a rejected step named `no_tool_call`, so a confused model still uses up steps and cannot loop forever.
- **Rejected calls use up a step**, as in the Step 2 world contract.
- **Token counts** include Gemini's thinking tokens as output tokens.

## Run the Step 3 gate

With your key in `.env` (`GEMINI_API_KEY=...`):

```bash
python -m carefetch.agent.check_agent --model gemini
```

Expected: three `PASS` lines and `Step 3 gate: 3/3 instructions solved`. Exit code 0 means all passed.
Traces go to `runs/step3_check/<time>/` (git-ignored). Without a key it prints a one-line setup message and exits with code 2.

## Verification evidence (2026-12-06)

- 73 new tests (174 in total, all passing): validator (29, including an agreement check that everything the validator accepts also runs in the world), scripted adapter and settings (6), the Gemini adapter against the SDK's real response types with a fake client (14, including the whole loop through the adapter), the agent loop (11), the judge (7), and the relay, shuffling and gate helpers (6).
- **Gate with a real LLM through the relay:** `python -m carefetch.agent.check_agent --model relay --shuffle-seed 2931`, with Claude reading each prompt file and replying with one tool call. Objects were shuffled by seed so the layout was not known in advance. Result: 3/3 (glasses found in the hallway after 3 empty rooms, 12 steps; keys and medicine, 11 steps; car request refused in 1 step). 0 rejected calls.
- **Not verified here:** live Gemini calls. This workspace cannot reach Google's API. Run the gate command above on a machine with a key; that is the only remaining check for Step 3.
