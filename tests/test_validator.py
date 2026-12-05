"""Tests for the command validator (Step 3)."""

from pathlib import Path

import pytest

from carefetch.agent.validator import ToolCallValidator
from carefetch.schemas.world import WorldConfig
from carefetch.world.apartment import ApartmentWorld, PublicState

CONFIG_PATH = Path(__file__).resolve().parents[1] / "configs/example_world.json"


@pytest.fixture
def config():
    return WorldConfig.model_validate_json(CONFIG_PATH.read_text())


@pytest.fixture
def validator(config):
    return ToolCallValidator(config)


def state_in(room, holding=None):
    """A public state with the robot in a room, optionally holding something."""
    return PublicState(robot_room=room, held_object=holding, step_number=0, terminated=False)


# --- Accepted calls ---------------------------------------------------------


@pytest.mark.parametrize("tool_name,arguments", [
    ("goto", {"room_name": "kitchen"}),
    ("scan_room", {}),
    ("scan_room", None),
    ("pick", {"object_name": "glasses"}),
    ("ask_human", {"question": "Which glasses?"}),
    ("done", {"success": False, "summary": "I cannot do that."}),
])
def test_valid_calls_are_accepted(validator, tool_name, arguments):
    decision = validator.check(tool_name, arguments, state_in("living_room"))
    assert decision.accepted
    assert decision.tool_call.tool_name == tool_name


def test_place_with_human_in_human_room_is_accepted(validator):
    decision = validator.check(
        "place", {"object_name": "phone", "place_name": "human"}, state_in("living_room", holding="phone"))
    assert decision.accepted


def test_place_in_current_room_is_accepted(validator):
    decision = validator.check(
        "place", {"object_name": "phone", "place_name": "kitchen"}, state_in("kitchen", holding="phone"))
    assert decision.accepted


# --- Rejected: whitelist and schema -----------------------------------------


@pytest.mark.parametrize("tool_name", [None, "", "fly", "open_door", "Goto"])
def test_unknown_or_missing_tools_are_rejected(validator, tool_name):
    decision = validator.check(tool_name, {}, state_in("living_room"))
    assert not decision.accepted and decision.tool_call is None
    assert decision.message


@pytest.mark.parametrize("arguments", [
    {},                                          # missing room_name
    {"room_name": "Kitchen"},                    # bad spelling
    {"room_name": "kitchen", "speed": "fast"},   # invented extra field
    {"room_name": 5},                            # wrong type
    "kitchen",                                   # not an object at all
])
def test_bad_arguments_are_rejected(validator, arguments):
    decision = validator.check("goto", arguments, state_in("living_room"))
    assert not decision.accepted
    assert "goto" in decision.message


# --- Rejected: preconditions ------------------------------------------------


def test_unknown_room_is_rejected_with_room_list(validator):
    decision = validator.check("goto", {"room_name": "garage"}, state_in("living_room"))
    assert not decision.accepted
    assert "garage" in decision.message and "kitchen" in decision.message


def test_unknown_object_is_rejected(validator):
    decision = validator.check("pick", {"object_name": "car_keys"}, state_in("living_room"))
    assert not decision.accepted and "car_keys" in decision.message


def test_pick_while_holding_is_rejected(validator):
    decision = validator.check("pick", {"object_name": "glasses"}, state_in("bedroom", holding="phone"))
    assert not decision.accepted and "already holding phone" in decision.message


@pytest.mark.parametrize("holding,arguments,room", [
    (None, {"object_name": "phone", "place_name": "human"}, "living_room"),       # holding nothing
    ("keys", {"object_name": "phone", "place_name": "human"}, "living_room"),     # holding something else
    ("phone", {"object_name": "phone", "place_name": "human"}, "kitchen"),        # person is elsewhere
    ("phone", {"object_name": "phone", "place_name": "bedroom"}, "kitchen"),      # not the current room
    ("phone", {"object_name": "phone", "place_name": "robot"}, "kitchen"),        # reserved name
    ("phone", {"object_name": "phone", "place_name": "garage"}, "kitchen"),       # no such room
])
def test_bad_place_calls_are_rejected(validator, holding, arguments, room):
    decision = validator.check("place", arguments, state_in(room, holding=holding))
    assert not decision.accepted


# --- Safety properties -------------------------------------------------------


def test_validator_never_uses_true_object_locations(validator):
    # Picking glasses in the kitchen passes validation even though they are in
    # the bedroom: the validator must not know that. The world answers instead.
    decision = validator.check("pick", {"object_name": "glasses"}, state_in("kitchen"))
    assert decision.accepted


def test_every_accepted_call_is_also_accepted_by_the_world(config, validator):
    """Agreement check: whatever the validator accepts, the world can run without raising."""
    rooms = sorted(config.room_names()) + ["garage"]
    objects = sorted(config.object_names()) + ["piano"]
    places = rooms + ["human", "robot"]
    candidate_calls = (
        [("goto", {"room_name": room}) for room in rooms]
        + [("pick", {"object_name": name}) for name in objects]
        + [("place", {"object_name": name, "place_name": place}) for name in objects for place in places]
        + [("scan_room", {})]
    )
    for start_room in sorted(config.room_names()):
        for held_object in [None] + sorted(config.object_names()):
            for tool_name, arguments in candidate_calls:
                world = ApartmentWorld(config)
                # Put the world into the state we want to test.
                world._robot_room = start_room
                world._held_object = held_object
                decision = ToolCallValidator(config).check(tool_name, arguments, world.public_state)
                if decision.accepted:
                    world.step(decision.tool_call)   # must not raise
                else:
                    with pytest.raises((ValueError, Exception)):
                        world.step(_unchecked_call(tool_name, arguments))


def _unchecked_call(tool_name, arguments):
    """Build a call without the validator, to show the world would refuse it too."""
    from carefetch.schemas.tools import TOOL_CALL_ADAPTER
    return TOOL_CALL_ADAPTER.validate_python({"tool_name": tool_name, "arguments": arguments})
