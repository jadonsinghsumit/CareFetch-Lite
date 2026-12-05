# CareFetch Lite

CareFetch helps people with limited mobility get household items such as
medicine, glasses or a phone. They ask a robot out loud, and it fetches the item.
A Gemini task agent plans the task. It keeps a **belief state** that records
where it thinks each object is and how sure it is, so it can tell when the
world has changed and recover when something goes wrong.

This lite version tests that idea **without a robotics simulator**. The robot
and the apartment are a small Python grid world made of rooms, objects and doors.
The agent controls the robot through six tools:

| Tool         | What it does                                     |
|--------------|--------------------------------------------------|
| `goto`       | Move the robot to a room                         |
| `scan_room`  | Look around the current room for objects         |
| `pick`       | Pick up an object (this can fail)                |
| `place`      | Put the held object down in a room or give it to the person |
| `ask_human`  | Ask the person a question                        |
| `done`       | End the task and report whether it worked        |

The world adds realistic failures on purpose: objects that move, blocked
doors, failed grasps and false observations.

## Project and AI guide

Start with [AGENTS.md](AGENTS.md) for the reading order and scope rules.
The [Project documentation](docs/README.md) summarizes the project plan,
team gates, current implementation and working run commands.

## Team

| Person          | Role                              | Steps      |
|-----------------|-----------------------------------|------------|
| Sumit Singh (Lead) | Core system and research result | 1, 3, 4, 5 |
| Sumit Chaurasia | Environment and evaluation        | 2, 6, 7    |
| Amiya           | Demo and presentation             | 8, 9       |

## Progress

| Step | What                                         | Owner           | Status      |
|------|----------------------------------------------|-----------------|-------------|
| 1    | Freeze scope and interfaces (schemas)        | Sumit Singh     | Done        |
| 2    | Grid-world apartment                         | Sumit Chaurasia | Implemented; tests and scripted samples pass |
| 3    | Gemini agent and validator                   | Sumit Singh     | Implemented; gate 3/3 with a real LLM via relay; live Gemini run pending a key |
| 4    | Belief manager B1/B2/B3 and FSM baseline     | Sumit Singh     | Done; one test per update rule, FSM solves single- and multi-step tasks |
| 5    | End-to-end integration and gate check        | Sumit Singh     | Done; gate 5/5 with a real LLM via relay (B3, noise on); live Gemini run pending a key |
| 6    | Task set (40 prompts), runner and pilot      | Sumit Chaurasia | Not implemented in this checkout |
| 7    | Run experiments E1 and E2                    | Sumit Chaurasia | Not implemented in this checkout |
| 8    | Streamlit demo and backup video              | Amiya           | Not implemented in this checkout |
| 9    | Report and slides                            | Amiya           | Not implemented in this checkout |

Steps 6-9 have no implementation yet. See [docs/agent.md](docs/agent.md) (Step 3),
[docs/belief.md](docs/belief.md) (Step 4) and [docs/integration.md](docs/integration.md) (Step 5)
for what was built and exactly what was verified.

## Gemini API key

The agent reads your key from a file called `.env` in the repo root (Git ignores it):

```
GEMINI_API_KEY=your-key
# Optional: GEMINI_MODEL=gemini-3.8-flash
```

Never paste the key into code, commits or chats.

## Run the Step 3 gate

```bash
python -m carefetch.agent.check_agent --model gemini
```

Expected: three `PASS` lines, then `Step 3 gate: 3/3 instructions solved`.

## Watch an episode live (for demos)

Plays one episode step by step: a map of the apartment, each proposed action, the
validator's verdict, the world's answer, and the memory the model sees next.
Hidden failures are shown to the audience but never to the robot.

```bash
python -m carefetch.runner.watch                         # FSM fetches the glasses
python -m carefetch.runner.watch --validator-demo        # 4 bad commands get blocked
python -m carefetch.runner.watch --instruction "Bring my keys and then my glasses" --failure moved --no-noise --variant B2
python -m carefetch.runner.watch --instruction "Bring my keys and then my glasses" --failure moved --no-noise --variant B3
python -m carefetch.runner.watch --model gemini --failure false_sighting   # live Gemini, key in .env
```

Other options: `--failure blocked|failed_pick|false_sighting`, `--delay 0.5`, `--seed`, `--no-color`.

## Run the Step 5 integration gate

```bash
python -m carefetch.runner.gate --model gemini   # with your key in .env
python -m carefetch.runner.gate --model fsm      # no key needed
```

Expected: five `PASS` lines, then `5/5 tasks succeeded, 0 invalid commands reached the world -> PASSED`.
Results (CSV and JSONL traces) go to `runs/step5_gate/`.

## Run the Step 2 samples

After setup, run these from the repo root. No API key is needed:

```bash
python -m carefetch.world.sample
python -m carefetch.world.sample --scenario moved --trace
```

The command prints five `PASS` lines and exits. It does not open a window,
request input, call Gemini or write output files. Run it from the repo root
using `-m`; `apartment.py` and `navigation.py` are supporting modules.

The five scripts check normal delivery and each injected failure. They use
fixed actions and isolate injected failures with perfect ordinary perception
and grasps. Read the [world handoff](docs/world.md) for the API, implementation
choices, test evidence and integration boundaries.

## Project layout

```
carefetch/schemas/      The shared contract (pydantic models)
    common.py           Naming rule and shared types
    tools.py            The six tools, their arguments, and ToolResult
    belief.py           BeliefEntry and BeliefState (B1 / B2 / B3)
    world.py            WorldConfig: rooms, doors, objects, noise, failures
    export.py           Writes the JSON Schema files below
carefetch/world/        Executable apartment, A* and scripted samples
carefetch/agent/        Validator, model adapters (Gemini, relay, scripted), agent loop
carefetch/tasks.py      Task definitions and the ground-truth judge
carefetch/belief/       Belief manager B1/B2/B3 and the B3 update rules
carefetch/baselines/    FSM baseline for experiment E1
carefetch/runner/       Episode runner (JSONL traces, CSV rows), the Step 5 gate, live viewer
schemas/                Generated JSON Schema files (do not edit by hand)
configs/                World configs; example_world.json has 5 rooms and 6 objects
docs/interfaces.md      How the parts talk to each other. Read this first.
docs/world.md           Step 2 API, choices, samples and verification evidence
docs/agent.md           Step 3 agent, gate command and verification evidence
docs/belief.md          Step 4 belief variants, FSM and verification evidence
docs/integration.md     Step 5 runner, gate definition and verification evidence
tests/                  Schema, navigation and world behavior tests
```

## Step 1: the interfaces

Steps 2, 3 and 4 are built in parallel, so they all code against the same
schemas. Start with [`docs/interfaces.md`](docs/interfaces.md).

Quick example:

```python
from carefetch.schemas.tools import TOOL_CALL_ADAPTER
from carefetch.schemas.world import WorldConfig

# Turn a plain dict (e.g. from Gemini) into a checked tool call.
tool_call = TOOL_CALL_ADAPTER.validate_python(
    {"tool_name": "pick", "arguments": {"object_name": "glasses"}}
)

# Load and check the example apartment.
with open("configs/example_world.json") as config_file:
    world_config = WorldConfig.model_validate_json(config_file.read())
```

If you change a schema, regenerate the JSON files and rerun the tests:

```bash
python -m carefetch.schemas.export
python -m pytest -q
```

## Setup

You need Python 3.12 or newer.

```bash
python -m venv .venv
source .venv/bin/activate        # On Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

## Run the tests

```bash
python -m pytest -q
```
