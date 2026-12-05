"""Step 5 integration gate: 5 of 5 sample tasks succeed with B3, and 0 invalid commands reach the world.

Gate setup (fixed, so results can be compared):
    * World: configs/example_world.json with its normal noise
      (90% detection, 5% false alarms, 95% grasp success).
    * No injected failures ("no failures" means no injectors; ordinary noise stays on).
    * Tasks: configs/gate_tasks.json (3 single-step, 2 multi-step).
    * Belief variant B3. World seed 101-105, one per task.

Usage, from the repo root:
    python -m carefetch.runner.gate --model gemini      # needs GEMINI_API_KEY in .env
    python -m carefetch.runner.gate --model fsm         # no key needed
    python -m carefetch.runner.gate --model relay --shuffle-seed 11

Results: runs/step5_gate/<time>/episodes.csv and one JSONL trace per task.
Exit code 0 only if the gate passes.
"""

import argparse
import json
import sys
from datetime import datetime
from pathlib import Path

from carefetch.agent.settings import MissingApiKeyError
from carefetch.runner.episode import CONTROLLER_NAMES, EpisodeRow, build_controller, run_episode, write_rows_to_csv
from carefetch.schemas.world import WorldConfig
from carefetch.tasks import Task
from carefetch.world.variations import with_shuffled_objects

REPO_ROOT = Path(__file__).resolve().parents[2]
CONFIG_PATH = REPO_ROOT / "configs" / "example_world.json"
GATE_TASKS_PATH = REPO_ROOT / "configs" / "gate_tasks.json"
FIRST_GATE_SEED = 101
REQUIRED_SUCCESSES = 5


def load_gate_tasks(tasks_path: Path = GATE_TASKS_PATH) -> list[Task]:
    return [Task.model_validate(task_fields) for task_fields in json.loads(tasks_path.read_text())]


def load_gate_world(shuffle_seed: int | None = None) -> WorldConfig:
    """The example apartment with its normal noise and no injected failures."""
    config = WorldConfig.model_validate_json(CONFIG_PATH.read_text())
    config.failure_injectors = []
    if shuffle_seed is not None:
        config = with_shuffled_objects(config, shuffle_seed)
    return config


def run_gate(controller_name: str, belief_variant: str, run_folder: Path,
             shuffle_seed: int | None = None, shared_adapter=None,
             print_progress=print) -> tuple[bool, list[EpisodeRow]]:
    """Run the five gate tasks. Returns (gate passed?, rows)."""
    config = load_gate_world(shuffle_seed)
    rows = []
    for task_index, task in enumerate(load_gate_tasks()):
        controller = build_controller(controller_name, task, config, run_folder / "relay", shared_adapter)
        if controller_name != "fsm":
            shared_adapter = controller   # reuse one Gemini or relay connection for every task
        row = run_episode(task, config, FIRST_GATE_SEED + task_index, controller_name, controller,
                          belief_variant, run_folder / f"{task.task_id}.jsonl")
        rows.append(row)
        label = "PASS" if row.success else "FAIL"
        print_progress(f"{label} {row.task_id}: {row.verdict_reason} steps={row.steps_used} "
                       f"rejected={row.rejected_calls} invalid_reached_world={row.invalid_calls_reached_world} "
                       f"tokens={row.input_tokens}+{row.output_tokens} model={row.model_id} stop={row.stop_reason}")
        if row.error_message:
            print_progress(f"    reason: {row.error_message[:300]}")
    write_rows_to_csv(rows, run_folder / "episodes.csv")

    successes = sum(row.success for row in rows)
    invalid_reached_world = sum(row.invalid_calls_reached_world for row in rows)
    gate_passed = successes >= REQUIRED_SUCCESSES and invalid_reached_world == 0
    print_progress(f"Step 5 gate ({controller_name}, {belief_variant}): {successes}/{len(rows)} tasks succeeded, "
                   f"{invalid_reached_world} invalid commands reached the world -> "
                   f"{'PASSED' if gate_passed else 'NOT PASSED'}. Results: {run_folder}")
    return gate_passed, rows


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", choices=CONTROLLER_NAMES, default="gemini")
    parser.add_argument("--variant", choices=["B1", "B2", "B3"], default="B3",
                        help="The gate is defined with B3; other variants are for comparison only.")
    parser.add_argument("--shuffle-seed", type=int, default=None,
                        help="Put objects in seeded random rooms instead of the example layout.")
    options = parser.parse_args()
    run_folder = REPO_ROOT / "runs" / "step5_gate" / datetime.now().strftime("%Y%m%d_%H%M%S")
    try:
        gate_passed, _ = run_gate(options.model, options.variant, run_folder, options.shuffle_seed,
                                  print_progress=lambda text: print(text, flush=True))
    except MissingApiKeyError as error:
        print(f"Setup problem: {error}", file=sys.stderr)
        return 2
    return 0 if gate_passed else 1


if __name__ == "__main__":
    sys.exit(main())
