"""Step 3 gate: the agent must solve 3 instructions against a stub world.

The stub world is the example apartment with perfect scans and grasps and no
injected failures, so only the agent's own decisions are being tested.

Usage, from the repo root:
    python -m carefetch.agent.check_agent --model gemini          # needs GEMINI_API_KEY in .env
    python -m carefetch.agent.check_agent --model relay --shuffle-seed 7

Each episode's steps are written as JSON lines to runs/step3_check/.
The command exits with code 0 only if all three instructions succeed.
"""

import argparse
import json
import sys
from dataclasses import asdict
from datetime import datetime
from pathlib import Path

from carefetch.agent.model_adapter import ModelAdapter
from carefetch.agent.settings import MissingApiKeyError
from carefetch.agent.task_agent import EpisodeOutcome, TaskAgent
from carefetch.schemas.world import WorldConfig
from carefetch.tasks import Task, TaskVerdict, judge_episode
from carefetch.world import ApartmentWorld
from carefetch.world.variations import with_shuffled_objects

REPO_ROOT = Path(__file__).resolve().parents[2]
CONFIG_PATH = REPO_ROOT / "configs" / "example_world.json"
RUNS_FOLDER = REPO_ROOT / "runs"

# The three gate instructions: one fetch, one two-object fetch, one impossible request.
GATE_TASKS = [
    Task(task_id="step3_single", task_type="single_step",
         instruction="Could you bring me my glasses, please?", target_objects=["glasses"]),
    Task(task_id="step3_multi", task_type="multi_step",
         instruction="I need my medicine and my keys.", target_objects=["medicine", "keys"]),
    Task(task_id="step3_infeasible", task_type="infeasible",
         instruction="Please bring my car round to the front door."),
]


def load_stub_world_config(shuffle_seed: int | None = None) -> WorldConfig:
    """The example apartment with no noise and no failures, optionally with shuffled objects."""
    config = WorldConfig.model_validate_json(CONFIG_PATH.read_text())
    config.perception.detection_probability = 1.0
    config.perception.false_positive_probability = 0.0
    config.manipulation.grasp_success_probability = 1.0
    config.failure_injectors = []
    if shuffle_seed is not None:
        config = with_shuffled_objects(config, shuffle_seed)
    return config


def run_gate_task(task: Task, config: WorldConfig, model_adapter: ModelAdapter,
                  trace_path: Path) -> tuple[EpisodeOutcome, TaskVerdict]:
    """Run one task, write its trace, and judge it against ground truth."""
    world = ApartmentWorld(config, human_reply=lambda question: task.human_answer)
    agent = TaskAgent(model_adapter)
    trace_path.parent.mkdir(parents=True, exist_ok=True)
    with trace_path.open("w") as trace_file:
        def write_step(step_record):
            trace_file.write(json.dumps({"task_id": task.task_id, **asdict(step_record)}) + "\n")
            trace_file.flush()
        outcome = agent.run_episode(world, config, task.instruction, on_step=write_step)
    verdict = judge_episode(task, world.debug_snapshot()["object_places"],
                            outcome.done_success_claim, outcome.questions_asked)
    return outcome, verdict


def build_model_adapter(model_name: str, relay_folder: Path) -> ModelAdapter:
    if model_name == "gemini":
        from carefetch.agent.gemini_adapter import GeminiModelAdapter
        from carefetch.agent.settings import load_gemini_settings
        return GeminiModelAdapter(load_gemini_settings())
    from carefetch.agent.relay_adapter import RelayModelAdapter
    return RelayModelAdapter(relay_folder)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", choices=["gemini", "relay"], default="gemini")
    parser.add_argument("--shuffle-seed", type=int, default=None,
                        help="Put objects in seeded random rooms instead of the example layout.")
    options = parser.parse_args()

    run_folder = RUNS_FOLDER / "step3_check" / datetime.now().strftime("%Y%m%d_%H%M%S")
    config = load_stub_world_config(options.shuffle_seed)
    try:
        model_adapter = build_model_adapter(options.model, run_folder / "relay")
    except MissingApiKeyError as error:
        print(f"Setup problem: {error}", file=sys.stderr)
        return 2

    passed_count = 0
    for task in GATE_TASKS:
        outcome, verdict = run_gate_task(task, config, model_adapter, run_folder / f"{task.task_id}.jsonl")
        passed_count += verdict.success
        label = "PASS" if verdict.success else "FAIL"
        print(f"{label} {task.task_id}: {verdict.reason} steps={outcome.steps_used} "
              f"rejected={outcome.rejected_calls} tokens={outcome.total_input_tokens}+{outcome.total_output_tokens} "
              f"model={outcome.model_id} stop={outcome.stop_reason}", flush=True)
        if outcome.error_message:
            print(f"    reason: {outcome.error_message[:300]}", flush=True)

    print(f"Step 3 gate: {passed_count}/{len(GATE_TASKS)} instructions solved. Traces: {run_folder}")
    return 0 if passed_count == len(GATE_TASKS) else 1


if __name__ == "__main__":
    sys.exit(main())
