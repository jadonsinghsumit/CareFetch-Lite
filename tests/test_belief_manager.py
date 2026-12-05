"""Tests for the belief manager: B1, B2 and B3 behaviour, inside real episodes."""

import random
from pathlib import Path

import pytest

from carefetch.belief.manager import BeliefManager
from carefetch.schemas.tools import TOOL_CALL_ADAPTER
from carefetch.schemas.world import FailureInjector, WorldConfig
from carefetch.world import ApartmentWorld

CONFIG_PATH = Path(__file__).resolve().parents[1] / "configs/example_world.json"


@pytest.fixture
def config():
    return WorldConfig.model_validate_json(CONFIG_PATH.read_text())


def make_call(tool_name, **arguments):
    return TOOL_CALL_ADAPTER.validate_python({"tool_name": tool_name, "arguments": arguments})


def play(world, manager, tool_name, **arguments):
    """Run one call through the world and let the belief manager see it, like the agent loop does."""
    tool_call = make_call(tool_name, **arguments)
    manager.before_action(tool_call, world.public_state)
    result = world.step(tool_call)
    manager.after_action(tool_call, result)
    return result


def perfect(config):
    config.perception.detection_probability = 1.0
    config.perception.false_positive_probability = 0.0
    config.manipulation.grasp_success_probability = 1.0
    return config


# --- B1 ---------------------------------------------------------------------------


def test_b1_keeps_nothing(config):
    world, manager = ApartmentWorld(config), BeliefManager("B1", config)
    play(world, manager, "goto", room_name="bedroom")
    play(world, manager, "scan_room")
    assert manager.state().entries == {}
    assert "No memory" in manager.memory_text()


# --- B2 ---------------------------------------------------------------------------


def test_b2_remembers_sightings_with_full_confidence(config):
    world, manager = ApartmentWorld(perfect(config)), BeliefManager("B2", config)
    play(world, manager, "goto", room_name="bedroom")
    play(world, manager, "scan_room")
    glasses = manager.state().entries["glasses"]
    assert (glasses.believed_place, glasses.confidence, glasses.last_seen_step) == ("bedroom", 1.0, 1)
    assert "glasses: bedroom" in manager.memory_text()


def test_b2_never_doubts_even_after_the_object_moved(config):
    config = perfect(config)
    config.failure_injectors = [FailureInjector(failure_type="object_moved", trigger_step=3,
                                                target_name="glasses", destination_room="kitchen")]
    world, manager = ApartmentWorld(config), BeliefManager("B2", config)
    play(world, manager, "goto", room_name="bedroom")
    play(world, manager, "scan_room")                       # sees glasses
    play(world, manager, "goto", room_name="hallway")
    play(world, manager, "goto", room_name="bedroom")       # glasses moved before this step
    play(world, manager, "scan_room")                       # does not see them
    play(world, manager, "pick", object_name="glasses")     # "not in this room"
    glasses = manager.state().entries["glasses"]
    assert glasses.believed_place == "bedroom" and glasses.confidence == 1.0 and glasses.validity == "valid"


# --- B3: the four rules inside an episode ------------------------------------------


def test_b3_fuse_a_sighting_gives_a_confident_belief(config):
    world, manager = ApartmentWorld(config), BeliefManager("B3", config)
    play(world, manager, "goto", room_name="bedroom")
    play(world, manager, "scan_room")
    glasses = manager.state().entries["glasses"]
    assert glasses.believed_place == "bedroom" and 0.7 < glasses.confidence < 1.0
    # Objects not seen are less likely in the bedroom, but not ruled out by one noisy miss.
    assert manager.room_probabilities("keys")["bedroom"] < 0.05
    assert manager.state().entries["keys"].believed_place is None


def test_b3_age_lowers_confidence_and_marks_old_entries_stale(config):
    world, manager = ApartmentWorld(perfect(config)), BeliefManager("B3", config)
    play(world, manager, "goto", room_name="bedroom")
    play(world, manager, "scan_room")
    fresh_confidence = manager.state().entries["glasses"].confidence
    for _ in range(9):
        play(world, manager, "ask_human", question="Still there?")
    old_entry = manager.state().entries["glasses"]
    assert old_entry.confidence < fresh_confidence
    assert old_entry.validity == "stale"
    assert "stale" in manager.memory_text()


def test_b3_contradiction_after_object_moved(config):
    config = perfect(config)
    config.failure_injectors = [FailureInjector(failure_type="object_moved", trigger_step=3,
                                                target_name="glasses", destination_room="kitchen")]
    world, manager = ApartmentWorld(config), BeliefManager("B3", config)
    play(world, manager, "goto", room_name="bedroom")
    play(world, manager, "scan_room")
    play(world, manager, "goto", room_name="hallway")
    play(world, manager, "goto", room_name="bedroom")
    play(world, manager, "pick", object_name="glasses")     # not here any more
    glasses = manager.state().entries["glasses"]
    assert glasses.validity == "contradicted"
    assert glasses.believed_place is None
    assert manager.room_probabilities("glasses")["bedroom"] == 0.0
    text = manager.memory_text()
    assert "Check again" in text and "ruled out: bedroom" in text


def test_b3_predict_and_verify_pick_and_scan(config):
    config = perfect(config)
    config.failure_injectors = [FailureInjector(failure_type="failed_pick", trigger_step=0, target_name="glasses")]
    world, manager = ApartmentWorld(config), BeliefManager("B3", config)
    play(world, manager, "goto", room_name="bedroom")
    play(world, manager, "scan_room")
    play(world, manager, "pick", object_name="glasses")     # forced grasp failure
    entry = manager.state().entries["glasses"]
    assert entry.expected_place == "robot" and entry.verified is False
    assert entry.validity == "valid" and entry.believed_place == "bedroom"   # still here
    play(world, manager, "scan_room")                       # expects to see the glasses here: confirmed
    entry = manager.state().entries["glasses"]
    assert entry.expected_place == "bedroom" and entry.verified is True
    play(world, manager, "pick", object_name="glasses")
    entry = manager.state().entries["glasses"]
    assert entry.believed_place == "robot" and entry.verified is True


def test_b3_tracks_holding_and_delivery(config):
    world, manager = ApartmentWorld(perfect(config)), BeliefManager("B3", config)
    play(world, manager, "pick", object_name="phone")
    assert manager.state().entries["phone"].believed_place == "robot"
    assert "phone: held by the robot" in manager.memory_text()
    play(world, manager, "place", object_name="phone", place_name="human")
    assert manager.state().entries["phone"].believed_place == "human"
    play(world, manager, "pick", object_name="tv_remote")
    play(world, manager, "goto", room_name="kitchen")
    play(world, manager, "place", object_name="tv_remote", place_name="kitchen")
    assert manager.state().entries["tv_remote"].believed_place == "kitchen"


def test_rejected_steps_age_b3_but_teach_nothing(config):
    world, manager = ApartmentWorld(perfect(config)), BeliefManager("B3", config)
    play(world, manager, "goto", room_name="bedroom")
    play(world, manager, "scan_room")
    before = manager.room_probabilities("glasses")["bedroom"]
    rejection = world.record_rejection("fly", "Unknown tool.")
    manager.after_action(None, rejection)
    assert manager.room_probabilities("glasses")["bedroom"] < before
    assert manager.state().current_step == 3


# --- Property: the state always fits the frozen schema ------------------------------


@pytest.mark.parametrize("variant", ["B1", "B2", "B3"])
def test_state_always_validates_over_random_noisy_episodes(config, variant):
    rooms = [room.name for room in config.rooms]
    objects = [world_object.name for world_object in config.objects]
    for episode_seed in range(60):
        chooser = random.Random(episode_seed)
        config.seed = episode_seed
        config.failure_injectors = [
            FailureInjector(failure_type="object_moved", trigger_step=chooser.randint(0, 10),
                            target_name=chooser.choice(objects), destination_room=chooser.choice(rooms)),
            FailureInjector(failure_type="false_observation", trigger_step=chooser.randint(0, 10),
                            target_name=chooser.choice(objects), destination_room=chooser.choice(rooms)),
        ]
        world, manager = ApartmentWorld(config), BeliefManager(variant, config)
        while not world.public_state.terminated:
            state = world.public_state
            options = [("goto", {"room_name": chooser.choice(rooms)}), ("scan_room", {})]
            if state.held_object is None:
                options.append(("pick", {"object_name": chooser.choice(objects)}))
            else:
                options.append(("place", {"object_name": state.held_object, "place_name": state.robot_room}))
            tool_name, arguments = chooser.choice(options)
            play(world, manager, tool_name, **arguments)
            belief_state = manager.state()                       # validates against the schema
            for entry in belief_state.entries.values():
                assert 0.0 <= entry.confidence <= 1.0
            for object_name in manager.state().entries:
                probabilities = manager.room_probabilities(object_name)
                if probabilities:
                    assert abs(sum(probabilities.values()) - 1.0) < 1e-9
            assert isinstance(manager.memory_text(), str)


# --- Wired into the agent loop -----------------------------------------------------


@pytest.mark.parametrize("variant,expected_text", [
    ("B1", "No memory"), ("B2", "glasses: bedroom"), ("B3", "glasses: bedroom (confidence"),
])
def test_agent_loop_sends_each_variants_memory_to_the_model(config, variant, expected_text):
    from carefetch.agent.model_adapter import ScriptedModelAdapter
    from carefetch.agent.task_agent import TaskAgent
    model = ScriptedModelAdapter([("goto", {"room_name": "bedroom"}), ("scan_room", {}),
                                  ("done", {"success": False, "summary": "stop"})])
    agent = TaskAgent(model, belief_tracker=BeliefManager(variant, config))
    outcome = agent.run_episode(ApartmentWorld(perfect(config)), config, "Bring me my glasses.")
    assert outcome.belief_variant == variant
    assert expected_text in model.received_results[1]["memory"]
    assert expected_text in outcome.step_records[1].memory_text


def test_b3_explains_a_sighting_in_a_different_room(config):
    # A false observation makes the glasses appear in the kitchen after they were seen in the bedroom.
    config = perfect(config)
    config.failure_injectors = [FailureInjector(failure_type="false_observation", trigger_step=0,
                                                target_name="glasses", destination_room="kitchen")]
    world, manager = ApartmentWorld(config), BeliefManager("B3", config)
    play(world, manager, "goto", room_name="bedroom")
    play(world, manager, "scan_room")
    play(world, manager, "goto", room_name="kitchen")
    play(world, manager, "scan_room")
    assert manager.state().entries["glasses"].validity == "contradicted"
    assert "the scan of kitchen saw it there instead" in manager.memory_text()
