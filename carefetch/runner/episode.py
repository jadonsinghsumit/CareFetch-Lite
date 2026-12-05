"""Run one complete episode end to end and record it.

This is where all the parts meet (the Step 5 integration):

    task + world config + seed
        -> ApartmentWorld (Step 2)
        -> controller: Gemini agent, relay, scripted model or FSM (Steps 3 and 4)
        -> validator (Step 3) and belief manager B1/B2/B3 (Step 4)
        -> judge against ground truth
        -> one JSONL trace file and one CSV-ready row

Each JSONL trace has one line per step (call, validation, result, belief
state) and a final "episode_end" line with the ground truth and the verdict.
"""

import json
import time
from dataclasses import asdict, dataclass
from pathlib import Path

from carefetch.agent.model_adapter import ModelAdapter
from carefetch.agent.task_agent import DEFAULT_TOKEN_LIMIT, StepRecord, TaskAgent
from carefetch.belief.manager import BeliefManager
from carefetch.schemas.world import WorldConfig
from carefetch.tasks import Task, judge_episode
from carefetch.world import ApartmentWorld

CONTROLLER_NAMES = ("gemini", "relay", "fsm")


@dataclass
class EpisodeRow:
    """One CSV row per episode, as the plan asks for."""

    task_id: str
    task_type: str
    controller: str
    model_id: str
    belief_variant: str
    seed: int
    success: bool
    verdict_reason: str
    stop_reason: str
    steps_used: int
    rejected_calls: int
    invalid_calls_reached_world: int
    questions_asked: int
    input_tokens: int
    output_tokens: int
    seconds: float
    injected_failures: int
    failed_grasps_exposed: int
    trace_file: str
    error_message: str = ""


def run_episode(
    task: Task,
    config: WorldConfig,
    seed: int,
    controller_name: str,
    model_adapter: ModelAdapter,
    belief_variant: str,
    trace_path: Path,
    token_limit: int = DEFAULT_TOKEN_LIMIT,
) -> EpisodeRow:
    """Run one task once and write its trace. Returns the CSV row."""
    episode_config = WorldConfig.model_validate_json(config.model_dump_json())
    episode_config.seed = seed
    world = ApartmentWorld(episode_config, human_reply=lambda question: task.human_answer)
    belief_manager = BeliefManager(belief_variant, episode_config)
    agent = TaskAgent(model_adapter, belief_tracker=belief_manager, token_limit=token_limit)

    trace_path.parent.mkdir(parents=True, exist_ok=True)
    started_at = time.monotonic()
    with trace_path.open("w") as trace_file:

        def write_step(step_record: StepRecord) -> None:
            line = {
                "kind": "step",
                "task_id": task.task_id,
                **asdict(step_record),
                "belief_state": belief_manager.state().model_dump(),
            }
            trace_file.write(json.dumps(line) + "\n")
            trace_file.flush()   # keep the trace even if the run is interrupted

        outcome = agent.run_episode(world, episode_config, task.instruction, on_step=write_step)
        ground_truth = world.debug_snapshot()
        verdict = judge_episode(task, ground_truth["object_places"],
                                outcome.done_success_claim, outcome.questions_asked)
        seconds = round(time.monotonic() - started_at, 3)
        trace_file.write(json.dumps({
            "kind": "episode_end",
            "task": task.model_dump(),
            "controller": controller_name,
            "seed": seed,
            "verdict": verdict.model_dump(),
            "stop_reason": outcome.stop_reason,
            "done_summary": outcome.done_summary,
            "ground_truth": ground_truth,
        }, default=str) + "\n")

    return EpisodeRow(
        task_id=task.task_id,
        task_type=task.task_type,
        controller=controller_name,
        model_id=outcome.model_id,
        belief_variant=belief_variant,
        seed=seed,
        success=verdict.success,
        verdict_reason=verdict.reason,
        stop_reason=outcome.stop_reason,
        steps_used=outcome.steps_used,
        rejected_calls=outcome.rejected_calls,
        invalid_calls_reached_world=outcome.invalid_calls_reached_world,
        questions_asked=len(outcome.questions_asked),
        input_tokens=outcome.total_input_tokens,
        output_tokens=outcome.total_output_tokens,
        seconds=seconds,
        injected_failures=len(ground_truth["failure_events"]),
        failed_grasps_exposed=sum(
            1 for outcome_entry in ground_truth["failed_pick_outcomes"] if outcome_entry["outcome"] == "grasp_failed"),
        trace_file=_path_for_csv(trace_path),
        error_message=outcome.error_message or "",
    )


def _path_for_csv(file_path: Path) -> str:
    """Show the trace path relative to the repo when possible, so CSVs work on every machine."""
    repo_root = Path(__file__).resolve().parents[2]
    try:
        return str(file_path.resolve().relative_to(repo_root))
    except ValueError:
        return str(file_path)


def build_controller(controller_name: str, task: Task, config: WorldConfig, relay_folder: Path,
                     shared_adapter: ModelAdapter | None = None) -> ModelAdapter:
    """Create the decision-maker for one episode.

    Gemini and relay adapters can be shared across episodes (start_episode
    resets them); the FSM is built per task because it reads the instruction.
    """
    if controller_name == "fsm":
        from carefetch.baselines.fsm import FsmController
        return FsmController(config, task.instruction)
    if shared_adapter is not None:
        return shared_adapter
    if controller_name == "gemini":
        from carefetch.agent.gemini_adapter import GeminiModelAdapter
        from carefetch.agent.settings import load_gemini_settings
        return GeminiModelAdapter(load_gemini_settings())
    if controller_name == "relay":
        from carefetch.agent.relay_adapter import RelayModelAdapter
        return RelayModelAdapter(relay_folder)
    raise ValueError(f"Unknown controller '{controller_name}'. Use one of: {', '.join(CONTROLLER_NAMES)}.")


def write_rows_to_csv(rows: list[EpisodeRow], csv_path: Path) -> None:
    """Write episode rows as CSV with a header line (standard library only)."""
    import csv
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    with csv_path.open("w", newline="") as csv_file:
        if not rows:
            return
        writer = csv.DictWriter(csv_file, fieldnames=list(asdict(rows[0]).keys()))
        writer.writeheader()
        for row in rows:
            writer.writerow(asdict(row))
