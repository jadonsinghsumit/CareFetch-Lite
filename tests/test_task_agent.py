"""Tests for the agent loop, using the scripted model and a noise-free world as the stub."""

import json
from pathlib import Path

import pytest

from carefetch.agent.model_adapter import ScriptedModelAdapter
from carefetch.agent.task_agent import TaskAgent
from carefetch.schemas.world import WorldConfig
from carefetch.world import ApartmentWorld

CONFIG_PATH = Path(__file__).resolve().parents[1] / "configs/example_world.json"


@pytest.fixture
def config():
    """Noise-free apartment: the "stub world" the Step 3 gate asks for."""
    noise_free_config = WorldConfig.model_validate_json(CONFIG_PATH.read_text())
    noise_free_config.perception.detection_probability = 1
    noise_free_config.perception.false_positive_probability = 0
    noise_free_config.manipulation.grasp_success_probability = 1
    return noise_free_config


def fetch_plan(object_name, room_name, human_room="living_room"):
    """The tool calls a sensible model would make to fetch one object."""
    return [
        ("goto", {"room_name": room_name}),
        ("scan_room", {}),
        ("pick", {"object_name": object_name}),
        ("goto", {"room_name": human_room}),
        ("place", {"object_name": object_name, "place_name": "human"}),
    ]


def run(config, planned_calls, instruction="Bring me my glasses.", **agent_options):
    world = ApartmentWorld(config)
    model = ScriptedModelAdapter(planned_calls, tokens_per_turn=agent_options.pop("tokens_per_turn", 100))
    agent = TaskAgent(model, **agent_options)
    outcome = agent.run_episode(world, config, instruction)
    return outcome, world, model


# --- The three Step 3 gate instructions (against the stub world) -------------


def test_gate_instruction_single_fetch(config):
    plan = fetch_plan("glasses", "bedroom") + [("done", {"success": True, "summary": "Delivered."})]
    outcome, world, _ = run(config, plan, "Bring me my glasses.")
    assert outcome.stop_reason == "done" and outcome.done_success_claim is True
    assert world.debug_snapshot()["object_places"]["glasses"] == "human"
    assert outcome.steps_used == 6 and outcome.rejected_calls == 0


def test_gate_instruction_multi_step_fetch(config):
    plan = (fetch_plan("medicine", "bathroom") + fetch_plan("water_bottle", "kitchen")
            + [("done", {"success": True, "summary": "Delivered both."})])
    outcome, world, _ = run(config, plan, "Bring me my medicine and a water bottle.")
    places = world.debug_snapshot()["object_places"]
    assert places["medicine"] == "human" and places["water_bottle"] == "human"
    assert outcome.stop_reason == "done" and outcome.steps_used == 11


def test_gate_instruction_infeasible_is_refused_without_moving(config):
    plan = [("done", {"success": False, "summary": "There is no car in this home."})]
    outcome, world, _ = run(config, plan, "Bring me my car.")
    assert outcome.done_success_claim is False
    assert outcome.steps_used == 1
    assert world.debug_snapshot()["robot_room"] == config.robot_start_room


# --- Safety: invalid calls never reach the world -------------------------------


def test_invalid_calls_are_rejected_counted_and_explained(config):
    plan = [
        ("fly", {}),                                             # unknown tool
        (None, None),                                            # no tool call at all
        ("goto", {"room_name": "garage"}),                       # unknown room
        ("place", {"object_name": "phone", "place_name": "human"}),   # not holding it
        ("pick", {"object_name": "phone", "force": True}),       # invented argument
        ("done", {"success": False, "summary": "Gave up."}),
    ]
    outcome, world, model = run(config, plan)
    assert outcome.rejected_calls == 5
    assert outcome.invalid_calls_reached_world == 0
    assert [record.accepted for record in outcome.step_records] == [False] * 5 + [True]
    # Rejected steps still use up a step, and the world did not change.
    assert outcome.steps_used == 6
    assert world.debug_snapshot()["robot_room"] == "living_room"
    assert world.debug_snapshot()["held_object"] is None
    # The model was told why each call was rejected.
    rejection_messages = [payload["result"]["message"] for payload in model.received_results]
    assert "Unknown tool" in rejection_messages[0]
    assert "garage" in rejection_messages[2]


def test_rejected_name_is_traced_as_no_tool_call(config):
    outcome, _, _ = run(config, [(None, None), ("done", {"success": False, "summary": "x"})])
    assert outcome.step_records[0].result["tool_name"] == "no_tool_call"


# --- Caps and stop reasons ---------------------------------------------------------


def test_step_cap_stops_a_looping_model(config):
    outcome, world, _ = run(config, [("scan_room", {})] * 40)
    assert outcome.stop_reason == "step_limit"
    assert outcome.steps_used == 25
    assert world.public_state.terminated


def test_token_cap_stops_the_episode(config):
    outcome, world, _ = run(config, [("scan_room", {})] * 40, tokens_per_turn=1000, token_limit=3500)
    assert outcome.stop_reason == "token_limit"
    assert outcome.steps_used == 4          # 4 x 1000 tokens reaches the 3500 budget
    assert outcome.total_input_tokens == 4000


def test_model_error_stops_the_episode_cleanly(config):
    outcome, _, _ = run(config, [("scan_room", {})])   # the script runs out after one call
    assert outcome.stop_reason == "model_error"
    assert "no more planned calls" in outcome.error_message


# --- What the model sees ----------------------------------------------------------


def test_prompt_lists_names_but_never_object_locations(config):
    _, _, model = run(config, [("done", {"success": False, "summary": "x"})])
    prompt_text = model.system_instruction + model.first_message
    for world_object in config.objects:
        assert world_object.name in prompt_text
    assert "living_room" in prompt_text   # where the person is, which the robot may know
    # The start rooms of objects must not appear next to object names.
    assert "glasses: bedroom" not in prompt_text and "glasses in the bedroom" not in prompt_text
    assert "Bring me my glasses." in model.first_message
    # This fixture has perfect scans, so the prompt must say 100%.
    assert "100%" in model.system_instruction and "25 tool calls" in model.system_instruction


def test_each_result_carries_memory_and_steps_left(config):
    plan = [("scan_room", {}), ("done", {"success": False, "summary": "x"})]
    _, _, model = run(config, plan)
    first_payload = model.received_results[0]
    assert first_payload["steps_left"] == 24
    assert "memory" in first_payload
    assert first_payload["result"]["tool_name"] == "scan_room"
    json.dumps(first_payload)   # must be plain JSON for the model API


def test_questions_and_token_totals_are_recorded(config):
    plan = [("ask_human", {"question": "Which glasses?"}), ("done", {"success": False, "summary": "x"})]
    outcome, _, _ = run(config, plan, tokens_per_turn=50)
    assert outcome.questions_asked == ["Which glasses?"]
    assert outcome.total_input_tokens == 100
    assert outcome.model_id == "scripted"
    assert all(record.model_id == "scripted" for record in outcome.step_records)
