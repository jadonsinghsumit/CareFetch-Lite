"""End-to-end integration tests (Step 5): world + controller + validator + belief + judge + traces."""

import csv
import json

import pytest

from carefetch.agent.model_adapter import ScriptedModelAdapter
from carefetch.runner.episode import run_episode, write_rows_to_csv
from carefetch.runner.gate import load_gate_tasks, load_gate_world, run_gate
from carefetch.schemas.belief import BeliefState
from carefetch.schemas.tools import ToolResult
from carefetch.schemas.world import FailureInjector

QUIET = lambda text: None  # noqa: E731  (silence progress lines in tests)


def test_gate_setup_matches_the_documented_definition():
    tasks = load_gate_tasks()
    assert len(tasks) == 5
    assert [task.task_type for task in tasks].count("multi_step") == 2
    config = load_gate_world()
    assert config.failure_injectors == []
    assert config.perception.detection_probability == 0.9     # normal noise stays on


def test_fsm_passes_the_gate_end_to_end(tmp_path):
    gate_passed, rows = run_gate("fsm", "B3", tmp_path, print_progress=QUIET)
    assert gate_passed, [(row.task_id, row.verdict_reason) for row in rows]
    assert all(row.invalid_calls_reached_world == 0 for row in rows)
    # One CSV row per episode, readable back.
    with (tmp_path / "episodes.csv").open() as csv_file:
        csv_rows = list(csv.DictReader(csv_file))
    assert [row["task_id"] for row in csv_rows] == [task.task_id for task in load_gate_tasks()]
    assert {row["belief_variant"] for row in csv_rows} == {"B3"}


@pytest.mark.parametrize("shuffle_seed", [1, 2, 3])
def test_fsm_passes_the_gate_in_shuffled_homes(tmp_path, shuffle_seed):
    gate_passed, rows = run_gate("fsm", "B3", tmp_path, shuffle_seed=shuffle_seed, print_progress=QUIET)
    assert sum(row.success for row in rows) >= 4          # noise can cost one task
    assert all(row.invalid_calls_reached_world == 0 for row in rows)


def test_trace_has_every_step_with_belief_state_and_an_end_line(tmp_path):
    task = load_gate_tasks()[0]
    config = load_gate_world()
    plan = [("goto", {"room_name": "bedroom"}), ("scan_room", {}), ("pick", {"object_name": "glasses"}),
            ("goto", {"room_name": "living_room"}), ("place", {"object_name": "glasses", "place_name": "human"}),
            ("done", {"success": True, "summary": "Delivered."})]
    row = run_episode(task, config, 101, "scripted", ScriptedModelAdapter(plan), "B3", tmp_path / "trace.jsonl")
    lines = [json.loads(line) for line in (tmp_path / "trace.jsonl").read_text().splitlines()]
    step_lines, end_line = lines[:-1], lines[-1]
    assert len(step_lines) == row.steps_used
    for line in step_lines:
        ToolResult.model_validate(line["result"])
        BeliefState.model_validate(line["belief_state"])
        assert line["belief_state"]["variant"] == "B3"
    assert end_line["kind"] == "episode_end"
    assert end_line["verdict"]["success"] == row.success
    assert end_line["ground_truth"]["object_places"]["glasses"] in ("human", "bedroom")


def test_scripted_invalid_calls_never_reach_the_world_in_a_full_episode(tmp_path):
    task = load_gate_tasks()[0]
    plan = [("teleport", {}), ("goto", {"room_name": "attic"}), ("pick", {"object_name": "sofa"}),
            ("place", {"object_name": "glasses", "place_name": "human"}), (None, None),
            ("done", {"success": False, "summary": "Stopping."})]
    row = run_episode(task, load_gate_world(), 101, "scripted", ScriptedModelAdapter(plan), "B3",
                      tmp_path / "trace.jsonl")
    assert row.rejected_calls == 5 and row.invalid_calls_reached_world == 0
    assert not row.success


def test_same_seed_and_same_decisions_replay_exactly(tmp_path):
    """World randomness repeats for the same seed, config and actions (FSM decisions are deterministic)."""
    _, first_rows = run_gate("fsm", "B3", tmp_path / "first", print_progress=QUIET)
    _, second_rows = run_gate("fsm", "B3", tmp_path / "second", print_progress=QUIET)
    def step_results(trace_file):
        lines = [json.loads(line) for line in open(trace_file)]
        return [line["result"] for line in lines if line["kind"] == "step"]

    for first_row, second_row in zip(first_rows, second_rows):
        assert step_results(first_row.trace_file) == step_results(second_row.trace_file)
        assert first_row.success == second_row.success


def test_failure_exposure_is_counted_in_the_row(tmp_path):
    task = load_gate_tasks()[0]
    config = load_gate_world()
    config.manipulation.grasp_success_probability = 1.0
    config.failure_injectors = [FailureInjector(failure_type="failed_pick", trigger_step=0, target_name="glasses")]
    plan = [("goto", {"room_name": "bedroom"}), ("pick", {"object_name": "glasses"}),
            ("pick", {"object_name": "glasses"}), ("done", {"success": False, "summary": "x"})]
    row = run_episode(task, config, 101, "scripted", ScriptedModelAdapter(plan), "B2", tmp_path / "t.jsonl")
    assert row.injected_failures == 1 and row.failed_grasps_exposed == 1


def test_csv_writer_handles_no_rows(tmp_path):
    write_rows_to_csv([], tmp_path / "empty.csv")
    assert (tmp_path / "empty.csv").read_text() == ""
