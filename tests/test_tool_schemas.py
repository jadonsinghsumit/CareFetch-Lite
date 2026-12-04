"""Tests for the six tool schemas and the tool result schema."""

import pytest
from pydantic import ValidationError

from carefetch.schemas.tools import (
    ALLOWED_TOOL_NAMES,
    TOOL_CALL_ADAPTER,
    GotoCall,
    PlaceCall,
    ScanRoomCall,
    ToolResult,
)


def test_there_are_exactly_six_tools():
    assert set(ALLOWED_TOOL_NAMES) == {"goto", "scan_room", "pick", "place", "ask_human", "done"}


def test_goto_dict_becomes_goto_call():
    raw_call = {"tool_name": "goto", "arguments": {"room_name": "kitchen"}}
    tool_call = TOOL_CALL_ADAPTER.validate_python(raw_call)
    assert isinstance(tool_call, GotoCall)
    assert tool_call.arguments.room_name == "kitchen"


def test_scan_room_works_without_arguments():
    tool_call = TOOL_CALL_ADAPTER.validate_python({"tool_name": "scan_room"})
    assert isinstance(tool_call, ScanRoomCall)


def test_place_can_hand_object_to_human():
    raw_call = {"tool_name": "place", "arguments": {"object_name": "glasses", "place_name": "human"}}
    tool_call = TOOL_CALL_ADAPTER.validate_python(raw_call)
    assert isinstance(tool_call, PlaceCall)
    assert tool_call.arguments.place_name == "human"


def test_unknown_tool_name_is_rejected():
    with pytest.raises(ValidationError):
        TOOL_CALL_ADAPTER.validate_python({"tool_name": "fly", "arguments": {}})


def test_extra_argument_is_rejected():
    raw_call = {"tool_name": "goto", "arguments": {"room_name": "kitchen", "speed": "fast"}}
    with pytest.raises(ValidationError):
        TOOL_CALL_ADAPTER.validate_python(raw_call)


def test_missing_argument_is_rejected():
    with pytest.raises(ValidationError):
        TOOL_CALL_ADAPTER.validate_python({"tool_name": "pick", "arguments": {}})


@pytest.mark.parametrize("bad_name", ["Kitchen", "living room", "1room", "", "room-2"])
def test_badly_spelled_names_are_rejected(bad_name):
    raw_call = {"tool_name": "goto", "arguments": {"room_name": bad_name}}
    with pytest.raises(ValidationError):
        TOOL_CALL_ADAPTER.validate_python(raw_call)


def test_empty_question_is_rejected():
    with pytest.raises(ValidationError):
        TOOL_CALL_ADAPTER.validate_python({"tool_name": "ask_human", "arguments": {"question": ""}})


def test_done_needs_success_and_summary():
    raw_call = {"tool_name": "done", "arguments": {"success": True, "summary": "Brought the glasses."}}
    tool_call = TOOL_CALL_ADAPTER.validate_python(raw_call)
    assert tool_call.arguments.success is True


def test_tool_call_survives_json_round_trip():
    original_call = GotoCall(arguments={"room_name": "bedroom"})
    json_text = original_call.model_dump_json()
    rebuilt_call = TOOL_CALL_ADAPTER.validate_json(json_text)
    assert rebuilt_call == original_call


def test_tool_result_with_observations():
    scan_result = ToolResult(
        step_number=3,
        tool_name="scan_room",
        status="success",
        message="You see: glasses.",
        robot_room="bedroom",
        observations=[{"object_name": "glasses", "room_name": "bedroom", "detected": True}],
    )
    assert scan_result.observations[0].detected is True
    assert scan_result.held_object is None


def test_tool_result_status_must_be_known():
    with pytest.raises(ValidationError):
        ToolResult(step_number=0, tool_name="goto", status="maybe", message="", robot_room="kitchen")
