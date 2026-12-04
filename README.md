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
| 1    | Freeze scope and interfaces (schemas)        | Sumit Singh     | In progress |
| 2    | Grid-world apartment                         | Sumit Caurasiya | Not started |
| 3    | Gemini agent and validator                   | Sumit Singh     | Not started |
| 4    | Belief manager B1/B2/B3 and FSM baseline     | Sumit Singh     | Not started |
| 5    | End-to-end integration and gate check        | Sumit Singh     | Not started |
| 6    | Task set (40 prompts), runner and pilot      | Sumit Caurasiya | Not started |
| 7    | Run experiments E1 and E2                    | Sumit Caurasiya | Not started |
| 8    | Streamlit demo and backup video              | Amiya           | Not started |
| 9    | Report and slides                            | Amiya           | Not started |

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
