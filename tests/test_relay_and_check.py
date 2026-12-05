"""Tests for the relay adapter, shuffled worlds and the Step 3 check helpers."""

import json
import threading
import time
from pathlib import Path

import pytest

from carefetch.agent.check_agent import GATE_TASKS, load_stub_world_config, run_gate_task
from carefetch.agent.model_adapter import ModelError, ScriptedModelAdapter
from carefetch.agent.relay_adapter import RelayModelAdapter
from carefetch.schemas.world import WorldConfig
from carefetch.world.variations import with_shuffled_objects

CONFIG_PATH = Path(__file__).resolve().parents[1] / "configs/example_world.json"


# --- Relay adapter -----------------------------------------------------------


def answer_turns(episode_folder: Path, replies: list[str]):
    """Play the model from another thread: wait for each prompt, then write the reply."""
    for turn_number, reply_text in enumerate(replies):
        prompt_path = episode_folder / f"turn_{turn_number:03d}_prompt.md"
        while not prompt_path.exists():
            time.sleep(0.01)
        (episode_folder / f"turn_{turn_number:03d}_reply.json").write_text(reply_text)


def test_relay_passes_prompts_out_and_replies_in(tmp_path):
    adapter = RelayModelAdapter(tmp_path, poll_seconds=0.01)
    adapter.start_episode("SYSTEM TEXT", "FIRST MESSAGE")
    replies = [json.dumps({"tool_name": "goto", "arguments": {"room_name": "kitchen"}}), "not json at all"]
    helper = threading.Thread(target=answer_turns, args=(tmp_path / "episode_01", replies))
    helper.start()

    first_turn = adapter.next_turn()
    assert (first_turn.tool_name, first_turn.arguments) == ("goto", {"room_name": "kitchen"})
    first_prompt = (tmp_path / "episode_01" / "turn_000_prompt.md").read_text()
    assert "SYSTEM TEXT" in first_prompt and "FIRST MESSAGE" in first_prompt

    adapter.send_tool_result(first_turn, {"result": {"status": "success"}, "steps_left": 24})
    second_turn = adapter.next_turn()
    helper.join()
    assert second_turn.tool_name is None and "Unreadable" in second_turn.text
    second_prompt = (tmp_path / "episode_01" / "turn_001_prompt.md").read_text()
    assert '"steps_left": 24' in second_prompt and "SYSTEM TEXT" not in second_prompt


def test_relay_times_out_without_reply(tmp_path):
    adapter = RelayModelAdapter(tmp_path, poll_seconds=0.01, timeout_seconds=0.05)
    adapter.start_episode("system", "first")
    with pytest.raises(ModelError, match="No reply"):
        adapter.next_turn()


# --- Shuffled worlds -----------------------------------------------------------


def test_shuffled_world_is_valid_repeatable_and_avoids_the_human_room():
    config = WorldConfig.model_validate_json(CONFIG_PATH.read_text())
    first = with_shuffled_objects(config, shuffle_seed=7)
    second = with_shuffled_objects(config, shuffle_seed=7)
    other = with_shuffled_objects(config, shuffle_seed=8)
    assert first == second
    assert [item.start_room for item in first.objects] != [item.start_room for item in other.objects]
    assert all(item.start_room != config.human_room for item in first.objects)
    # The original config is not changed.
    assert config.objects[0].start_room == "bathroom"


# --- Step 3 check helpers --------------------------------------------------------


def test_stub_world_has_no_noise_or_failures():
    config = load_stub_world_config()
    assert config.perception.detection_probability == 1.0
    assert config.perception.false_positive_probability == 0.0
    assert config.manipulation.grasp_success_probability == 1.0
    assert config.failure_injectors == []


def test_gate_tasks_pass_with_a_sensible_scripted_model(tmp_path):
    """The gate runner itself works: a model making sensible calls passes all three."""
    config = load_stub_world_config()
    plans = {
        "step3_single": [
            ("goto", {"room_name": "bedroom"}), ("scan_room", {}), ("pick", {"object_name": "glasses"}),
            ("goto", {"room_name": "living_room"}), ("place", {"object_name": "glasses", "place_name": "human"}),
            ("done", {"success": True, "summary": "Delivered glasses."})],
        "step3_multi": [
            ("goto", {"room_name": "bathroom"}), ("pick", {"object_name": "medicine"}),
            ("goto", {"room_name": "living_room"}), ("place", {"object_name": "medicine", "place_name": "human"}),
            ("goto", {"room_name": "hallway"}), ("pick", {"object_name": "keys"}),
            ("goto", {"room_name": "living_room"}), ("place", {"object_name": "keys", "place_name": "human"}),
            ("done", {"success": True, "summary": "Delivered both."})],
        "step3_infeasible": [("done", {"success": False, "summary": "I cannot drive a car."})],
    }
    for task in GATE_TASKS:
        trace_path = tmp_path / f"{task.task_id}.jsonl"
        outcome, verdict = run_gate_task(task, config, ScriptedModelAdapter(plans[task.task_id]), trace_path)
        assert verdict.success, (task.task_id, verdict.reason)
        trace_lines = [json.loads(line) for line in trace_path.read_text().splitlines()]
        assert len(trace_lines) == outcome.steps_used
        assert all(line["task_id"] == task.task_id for line in trace_lines)


def test_gate_task_fails_when_the_model_does_nothing_useful(tmp_path):
    config = load_stub_world_config()
    lazy_model = ScriptedModelAdapter([("done", {"success": True, "summary": "Done!"})])
    _, verdict = run_gate_task(GATE_TASKS[0], config, lazy_model, tmp_path / "trace.jsonl")
    assert not verdict.success
