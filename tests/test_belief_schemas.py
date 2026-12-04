"""Tests for the belief entry and belief state schemas."""

import pytest
from pydantic import ValidationError

from carefetch.schemas.belief import BeliefEntry, BeliefState


def make_glasses_entry(**changes):
    """Build a valid entry for the glasses, with optional changes for a test."""
    entry_fields = {
        "object_name": "glasses",
        "believed_place": "bedroom",
        "confidence": 0.9,
        "last_seen_step": 2,
        "source": "scan",
    }
    entry_fields.update(changes)
    return BeliefEntry(**entry_fields)


def test_valid_entry_has_sensible_defaults():
    glasses_entry = make_glasses_entry()
    assert glasses_entry.validity == "valid"
    assert glasses_entry.expected_place is None
    assert glasses_entry.verified is None


@pytest.mark.parametrize("bad_confidence", [-0.1, 1.5])
def test_confidence_must_be_between_zero_and_one(bad_confidence):
    with pytest.raises(ValidationError):
        make_glasses_entry(confidence=bad_confidence)


def test_unknown_place_must_have_zero_confidence():
    with pytest.raises(ValidationError):
        make_glasses_entry(believed_place=None, confidence=0.5)
    unknown_entry = make_glasses_entry(believed_place=None, confidence=0.0, last_seen_step=None)
    assert unknown_entry.believed_place is None


def test_verified_needs_an_expectation():
    with pytest.raises(ValidationError):
        make_glasses_entry(verified=True)
    checked_entry = make_glasses_entry(expected_place="bedroom", verified=False)
    assert checked_entry.verified is False


def test_unknown_source_is_rejected():
    with pytest.raises(ValidationError):
        make_glasses_entry(source="guess")


def test_belief_state_holds_entries():
    belief_state = BeliefState(variant="B3", current_step=5, entries={"glasses": make_glasses_entry()})
    assert belief_state.entries["glasses"].believed_place == "bedroom"


def test_key_must_match_object_name():
    with pytest.raises(ValidationError):
        BeliefState(variant="B3", current_step=5, entries={"phone": make_glasses_entry()})


def test_entry_cannot_come_from_the_future():
    with pytest.raises(ValidationError):
        BeliefState(variant="B2", current_step=1, entries={"glasses": make_glasses_entry(last_seen_step=4)})


def test_b1_must_stay_empty():
    assert BeliefState(variant="B1").entries == {}
    with pytest.raises(ValidationError):
        BeliefState(variant="B1", current_step=5, entries={"glasses": make_glasses_entry()})


def test_belief_state_survives_json_round_trip():
    original_state = BeliefState(variant="B3", current_step=5, entries={"glasses": make_glasses_entry()})
    rebuilt_state = BeliefState.model_validate_json(original_state.model_dump_json())
    assert rebuilt_state == original_state
