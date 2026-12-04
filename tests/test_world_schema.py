"""Tests for the world configuration schema and the example apartment."""

import json
from pathlib import Path

import pytest
from pydantic import ValidationError

from carefetch.schemas.world import GridCell, WorldConfig

EXAMPLE_WORLD_PATH = Path(__file__).resolve().parent.parent / "configs" / "example_world.json"


def load_example_world_dict() -> dict:
    """Read the example apartment as a plain dict, so tests can change it."""
    return json.loads(EXAMPLE_WORLD_PATH.read_text())


def test_example_world_loads():
    world_config = WorldConfig.model_validate(load_example_world_dict())
    # The plan asks for 5 rooms and 6 objects.
    assert len(world_config.rooms) == 5
    assert len(world_config.objects) == 6
    assert world_config.human_room == "living_room"


def test_room_contains_its_own_cells_only():
    world_config = WorldConfig.model_validate(load_example_world_dict())
    bedroom = world_config.room_by_name("bedroom")
    assert bedroom.contains(GridCell(column=0, row=0))
    assert bedroom.contains(GridCell(column=3, row=3))
    assert not bedroom.contains(GridCell(column=4, row=0))
    assert len(bedroom.floor_cells()) == 16


def test_duplicate_names_are_rejected():
    world_dict = load_example_world_dict()
    world_dict["objects"].append({"name": "kitchen", "start_room": "kitchen"})
    with pytest.raises(ValidationError, match="more than once"):
        WorldConfig.model_validate(world_dict)


def test_reserved_names_are_rejected():
    world_dict = load_example_world_dict()
    world_dict["objects"].append({"name": "human", "start_room": "kitchen"})
    with pytest.raises(ValidationError, match="reserved"):
        WorldConfig.model_validate(world_dict)


def test_room_outside_grid_is_rejected():
    world_dict = load_example_world_dict()
    world_dict["grid_width"] = 10
    with pytest.raises(ValidationError, match="does not fit"):
        WorldConfig.model_validate(world_dict)


def test_overlapping_rooms_are_rejected():
    world_dict = load_example_world_dict()
    world_dict["rooms"][1]["top_left"] = {"column": 2, "row": 0}
    with pytest.raises(ValidationError, match="overlap"):
        WorldConfig.model_validate(world_dict)


def test_door_inside_a_room_is_rejected():
    world_dict = load_example_world_dict()
    world_dict["doors"][0]["cell"] = {"column": 1, "row": 3}
    with pytest.raises(ValidationError, match="sits inside"):
        WorldConfig.model_validate(world_dict)


def test_door_must_touch_both_rooms():
    world_dict = load_example_world_dict()
    # Column 4, row 4 is a wall cell next to the hallway but not next to the bedroom.
    world_dict["doors"][0]["cell"] = {"column": 4, "row": 4}
    with pytest.raises(ValidationError, match="does not touch"):
        WorldConfig.model_validate(world_dict)


def test_room_without_a_door_is_rejected():
    world_dict = load_example_world_dict()
    world_dict["doors"] = [door for door in world_dict["doors"] if door["name"] != "kitchen_door"]
    with pytest.raises(ValidationError, match="no door path"):
        WorldConfig.model_validate(world_dict)


def test_object_in_unknown_room_is_rejected():
    world_dict = load_example_world_dict()
    world_dict["objects"][0]["start_room"] = "garage"
    with pytest.raises(ValidationError, match="unknown room"):
        WorldConfig.model_validate(world_dict)


def test_unknown_field_is_rejected():
    world_dict = load_example_world_dict()
    world_dict["gravity"] = 9.8
    with pytest.raises(ValidationError):
        WorldConfig.model_validate(world_dict)


def test_all_four_failure_types_are_accepted():
    world_dict = load_example_world_dict()
    world_dict["failure_injectors"] = [
        {"failure_type": "object_moved", "trigger_step": 3, "target_name": "glasses", "destination_room": "kitchen"},
        {"failure_type": "door_blocked", "trigger_step": 2, "target_name": "bedroom_door"},
        {"failure_type": "failed_pick", "trigger_step": 0, "target_name": "medicine"},
        {"failure_type": "false_observation", "trigger_step": 1, "target_name": "phone", "destination_room": "bedroom"},
    ]
    world_config = WorldConfig.model_validate(world_dict)
    assert len(world_config.failure_injectors) == 4


def test_object_moved_needs_destination():
    world_dict = load_example_world_dict()
    world_dict["failure_injectors"] = [
        {"failure_type": "object_moved", "trigger_step": 3, "target_name": "glasses"},
    ]
    with pytest.raises(ValidationError, match="needs a destination_room"):
        WorldConfig.model_validate(world_dict)


def test_door_blocked_must_target_a_door():
    world_dict = load_example_world_dict()
    world_dict["failure_injectors"] = [
        {"failure_type": "door_blocked", "trigger_step": 2, "target_name": "glasses"},
    ]
    with pytest.raises(ValidationError, match="targets unknown"):
        WorldConfig.model_validate(world_dict)


def test_world_config_survives_json_round_trip():
    original_config = WorldConfig.model_validate(load_example_world_dict())
    rebuilt_config = WorldConfig.model_validate_json(original_config.model_dump_json())
    assert rebuilt_config == original_config
