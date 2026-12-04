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

## Team

| Person          | Role                              | Steps      |
|-----------------|-----------------------------------|------------|
| Sumit Singh (Lead) | Core system and research result | 1, 3, 4, 5 |
| Sumit Caurasiya | Environment and evaluation        | 2, 6, 7    |
| Amiya           | Demo and presentation             | 8, 9       |

## Progress

| Step | What                                         | Owner           | Status      |
|------|----------------------------------------------|-----------------|-------------|
| 1    | Freeze scope and interfaces (schemas)        | Sumit Singh     | Done        |
| 2    | Grid-world apartment                         | Sumit Caurasiya | Not started |
| 3    | Gemini agent and validator                   | Sumit Singh     | Not started |
| 4    | Belief manager B1/B2/B3 and FSM baseline     | Sumit Singh     | Not started |
| 5    | End-to-end integration and gate check        | Sumit Singh     | Not started |
| 6    | Task set (40 prompts), runner and pilot      | Sumit Caurasiya | Not started |
| 7    | Run experiments E1 and E2                    | Sumit Caurasiya | Not started |
| 8    | Streamlit demo and backup video              | Amiya           | Not started |
| 9    | Report and slides                            | Amiya           | Not started |

## Project layout

```
carefetch/schemas/      The shared contract (pydantic models)
    common.py           Naming rule and shared types
    tools.py            The six tools, their arguments, and ToolResult
    belief.py           BeliefEntry and BeliefState (B1 / B2 / B3)
    world.py            WorldConfig: rooms, doors, objects, noise, failures
    export.py           Writes the JSON Schema files below
schemas/                Generated JSON Schema files (do not edit by hand)
configs/                World configs; example_world.json has 5 rooms and 6 objects
docs/interfaces.md      How the parts talk to each other. Read this first.
tests/                  pytest tests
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
pytest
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
pytest
```
