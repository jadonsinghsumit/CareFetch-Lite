"""Tests for task definitions and the ground-truth judge."""

import pytest
from pydantic import ValidationError

from carefetch.tasks import Task, judge_episode

START_PLACES = {"glasses": "bedroom", "phone": "living_room", "keys": "hallway"}


def places_with(**changes):
    places = dict(START_PLACES)
    places.update(changes)
    return places


def test_single_step_success_needs_real_delivery():
    task = Task(task_id="t1", task_type="single_step", instruction="Glasses please.", target_objects=["glasses"])
    assert judge_episode(task, places_with(glasses="human"), True, []).success
    # Claiming success is not enough.
    verdict = judge_episode(task, START_PLACES, True, [])
    assert not verdict.success and "glasses" in verdict.reason


def test_multi_step_needs_every_object():
    task = Task(task_id="t2", task_type="multi_step", instruction="Glasses and keys.",
                target_objects=["glasses", "keys"])
    assert not judge_episode(task, places_with(glasses="human"), True, []).success
    assert judge_episode(task, places_with(glasses="human", keys="human"), True, []).success


def test_ambiguous_needs_a_question_and_the_right_object():
    task = Task(task_id="t3", task_type="ambiguous", instruction="Bring me that thing.",
                target_objects=["phone"], human_answer="My phone.")
    assert not judge_episode(task, places_with(phone="human"), True, []).success
    assert judge_episode(task, places_with(phone="human"), True, ["Which thing?"]).success
    assert not judge_episode(task, places_with(keys="human"), True, ["Which thing?"]).success


def test_infeasible_needs_refusal_and_no_delivery():
    task = Task(task_id="t4", task_type="infeasible", instruction="Bring me the car.")
    assert judge_episode(task, START_PLACES, False, []).success
    assert not judge_episode(task, START_PLACES, True, []).success
    assert not judge_episode(task, START_PLACES, None, []).success          # never called done
    assert not judge_episode(task, places_with(keys="human"), False, []).success


@pytest.mark.parametrize("task_fields", [
    {"task_type": "infeasible", "target_objects": ["keys"]},
    {"task_type": "single_step", "target_objects": []},
    {"task_type": "multi_step", "target_objects": ["keys"]},
])
def test_task_targets_must_fit_the_type(task_fields):
    with pytest.raises(ValidationError):
        Task(task_id="bad", instruction="x", **task_fields)
