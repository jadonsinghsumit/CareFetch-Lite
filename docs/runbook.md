# Run guide and implementation status

Baseline inspected: 2026-12-05. Recheck the code and README progress when using this later.

## What exists today

| Path | Implemented purpose |
|---|---|
| `carefetch/schemas/common.py` | Shared name, probability and step types |
| `carefetch/schemas/tools.py` | Six tool argument/call models, call adapter and result/observation models |
| `carefetch/schemas/belief.py` | Belief entry/state fields and validation, including empty B1 |
| `carefetch/schemas/world.py` | Apartment config validation and room helpers |
| `carefetch/schemas/export.py` | Deterministic export of 11 JSON Schema files |
| `schemas/` | Generated JSON schemas; includes `tools/` argument schemas |
| `configs/example_world.json` | Valid 13×9 grid: 5 rooms, 6 objects, 4 open doors; seed 42 |
| `carefetch/world/` | Executable world, A* navigation and scripted samples |
| `tests/` | Schema checks plus navigation, tool execution, noise, injectors and episode lifecycle tests |
| `docs/interfaces.md` | Shared contract between planned components |

The example starts the robot and human in `living_room`. Objects start in bathroom (`medicine`), bedroom (`glasses`), kitchen (`water_bottle`), hallway (`keys`), and living room (`phone`, `tv_remote`). Detection probability is 0.9, false positives 0.05, grasp success 0.95; no injectors are configured.

Steps 1 to 5 are implemented. The Gemini agent, validator and model adapters are in `carefetch/agent/` (see [agent handoff](agent.md)). The belief manager (B1/B2/B3) and FSM baseline are in `carefetch/belief/` and `carefetch/baselines/` (see [belief handoff](belief.md)). The end-to-end episode runner and Step 5 gate are in `carefetch/runner/` (see [integration handoff](integration.md)). There is no prompt dataset, results analysis or Streamlit app yet. World defensive precondition checks are described in [world handoff](world.md); Step 3 still owns the validator.

## Set up from the repository root

Requires Python 3.12 or newer (see `pyproject.toml`). Use a shell where `python3.12` resolves to an installed interpreter, or substitute the full path to one.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python --version
python -m pip install -r requirements.txt
python -m pytest -q
```

On Windows, use `py -3.12 -m venv .venv`, then `.venv\Scripts\activate` in Command Prompt (PowerShell: `.venv\Scripts\Activate.ps1`). Run commands from the repo root; pytest config supplies the project import path. Current dependencies are Pydantic 2, pytest and NumPy. No API key, cloud account or paid API call is needed for this stage.

If using pyenv and the shim reports an unavailable interpreter, select an installed 3.12+ version before creating the venv. Merely finding a `python3.12` shim does not prove it will run.

## Run the world samples

```bash
python -m carefetch.world.sample
python -m carefetch.world.sample --scenario moved --trace
```

Five scripted checks run without Gemini. See [world handoff](world.md) for expected
outputs, API examples, configuration choices and detailed validation evidence.
The scripts are Step 2 checks; they are not the future experiment runner.

## Small working schema example

With the environment active, run this from the repo root:

```bash
python - <<'PYTHON'
from pathlib import Path
from carefetch.schemas.tools import TOOL_CALL_ADAPTER
from carefetch.schemas.world import WorldConfig

world = WorldConfig.model_validate_json(
    Path("configs/example_world.json").read_text()
)
call = TOOL_CALL_ADAPTER.validate_python(
    {"tool_name": "pick", "arguments": {"object_name": "glasses"}}
)
print(f"{len(world.rooms)} rooms, {len(world.objects)} objects, {len(world.doors)} doors")
print(call.model_dump())
PYTHON
```

Expected: `5 rooms, 6 objects, 4 doors`, then a validated `pick` call. This validates structure only; it does not move a robot or perform the pick.

## Changing schemas

The Step 1 contract is frozen for parallel work. Follow the coordination rule in `docs/interfaces.md` before changing it. Once a change is agreed:

1. Edit the Python models in `carefetch/schemas/` and relevant tests.
2. Regenerate: `python -m carefetch.schemas.export`.
3. Update `docs/interfaces.md` if behavior or fields changed.
4. Run `python -m pytest -q` and review `git diff` for contract changes.

Do not regenerate as a substitute for understanding a schema mismatch. Existing tests compare generated JSON exactly against Python-model exports.

## Future run support

Add runnable instructions here only as the corresponding implementation lands. The final repo needs a single experiment command, per-episode CSV, JSONL traces and a demo command. `google-genai` is now a requirement (Step 3). Future dependencies may include pandas, SciPy or statsmodels, matplotlib and Streamlit, according to the plan. Retries use a small built-in backoff loop instead of tenacity. The Gemini key and model are read from `.env` (see [agent handoff](agent.md)); the token cap defaults to 80,000 tokens per episode.

## Verification record and limits

Step 2 was verified in a temporary environment using Python 3.12.11, NumPy 2.5.5, Pydantic 2.14.4 and pytest 9.2.0. The commands below passed:

```bash
python -m pytest -q                    # 100 passed
python -m carefetch.world.sample       # all five samples passed
```

The original 56 schema tests still pass. The 44 new cases check navigation, execution, noise, failure injection and episode lifecycle. Full evidence and limits are in [world handoff](world.md). This verifies Step 2, not B3 integration or E1/E2.

All 14 PDF pages were text-extracted and read. Poppler and PyMuPDF were unavailable for diagram rendering during the initial review; diagram layout was not independently verified. Text and existing interface documentation provided the requirements recorded here.

The local `scratch/` source PDFs are ignored by Git. Share those separately if a collaborator needs the originals; do not silently change the user's ignore rules. Existing `.gitignore` edits and `.DS_Store` were present before this work and are unrelated to these guides.
