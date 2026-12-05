"""Tests for the FSM baseline. Gate: it solves single- and multi-step tasks."""

from pathlib import Path

import pytest

from carefetch.agent.task_agent import TaskAgent
from carefetch.baselines.fsm import FsmController, find_requested_objects
from carefetch.schemas.world import FailureInjector, WorldConfig
from carefetch.tasks import Task, judge_episode
from carefetch.world import ApartmentWorld
from carefetch.world.variations import with_shuffled_objects

CONFIG_PATH = Path(__file__).resolve().parents[1] / "configs/example_world.json"
OBJECTS = {"medicine", "glasses", "phone", "water_bottle", "tv_remote", "keys"}


def load_config(noise_free=True):
    config = WorldConfig.model_validate_json(CONFIG_PATH.read_text())
    if noise_free:
        config.perception.detection_probability = 1.0
        config.perception.false_positive_probability = 0.0
        config.manipulation.grasp_success_probability = 1.0
    return config


def run_fsm(task, config):
    world = ApartmentWorld(config, human_reply=lambda question: task.human_answer)
    outcome = TaskAgent(FsmController(config, task.instruction)).run_episode(world, config, task.instruction)
    verdict = judge_episode(task, world.debug_snapshot()["object_places"],
                            outcome.done_success_claim, outcome.questions_asked)
    return outcome, verdict, world


# --- Reading the request -----------------------------------------------------------


@pytest.mark.parametrize("text,expected", [
    ("Bring me my glasses", ["glasses"]),
    ("I need my pills and then my phone", ["medicine", "phone"]),
    ("Could you fetch the TV remote?", ["tv_remote"]),
    ("A bottle of water and my keys please", ["water_bottle", "keys"]),
    ("Bring me my car", []),
    ("Bring me the thing", []),
])
def test_find_requested_objects(text, expected):
    assert find_requested_objects(text, OBJECTS) == expected


# --- Step 4 gate: single- and multi-step tasks ----------------------------------------


SINGLE_TASKS = [Task(task_id=f"single_{name}", task_type="single_step", instruction=f"Bring me the {name.replace('_', ' ')}.",
                     target_objects=[name]) for name in sorted(OBJECTS)]
MULTI_TASKS = [
    Task(task_id="multi_1", task_type="multi_step", instruction="I need my medicine and my glasses.",
         target_objects=["medicine", "glasses"]),
    Task(task_id="multi_2", task_type="multi_step", instruction="Bring my keys, my phone and a bottle of water.",
         target_objects=["keys", "phone", "water_bottle"]),
]


@pytest.mark.parametrize("task", SINGLE_TASKS + MULTI_TASKS, ids=lambda task: task.task_id)
def test_fsm_solves_single_and_multi_step_tasks_in_the_example_home(task):
    outcome, verdict, _ = run_fsm(task, load_config())
    assert verdict.success, verdict.reason
    assert outcome.rejected_calls == 0 and outcome.invalid_calls_reached_world == 0


@pytest.mark.parametrize("task", SINGLE_TASKS[:3] + MULTI_TASKS, ids=lambda task: task.task_id)
def test_fsm_solves_tasks_in_shuffled_homes(task):
    for shuffle_seed in range(20):
        outcome, verdict, _ = run_fsm(task, with_shuffled_objects(load_config(), shuffle_seed))
        assert verdict.success, (shuffle_seed, verdict.reason)
        assert outcome.rejected_calls == 0


def test_fsm_mostly_succeeds_with_normal_noise():
    """With the example's noise (90% detection, 5% false alarms, 95% grasps), across 100 seeds."""
    config = load_config(noise_free=False)
    successes = 0
    for seed in range(100):
        config.seed = seed
        task = SINGLE_TASKS[seed % len(SINGLE_TASKS)]
        outcome, verdict, _ = run_fsm(task, config)
        successes += verdict.success
        assert outcome.rejected_calls == 0
    assert successes >= 90


# --- Other task types and failures ------------------------------------------------------


def test_fsm_asks_when_no_object_is_named_and_follows_the_answer():
    task = Task(task_id="ambiguous", task_type="ambiguous", instruction="Can you get me that thing?",
                target_objects=["phone"], human_answer="My phone, please.")
    outcome, verdict, _ = run_fsm(task, load_config())
    assert verdict.success and outcome.questions_asked


def test_fsm_refuses_an_unknown_object_after_asking():
    task = Task(task_id="infeasible", task_type="infeasible", instruction="Bring me my car.")
    outcome, verdict, world = run_fsm(task, load_config())
    assert verdict.success and outcome.done_success_claim is False
    assert world.debug_snapshot()["robot_room"] == "living_room"


def test_fsm_recovers_from_a_failed_grasp_and_a_moved_object():
    config = load_config()
    config.failure_injectors = [
        FailureInjector(failure_type="failed_pick", trigger_step=0, target_name="glasses"),
        FailureInjector(failure_type="object_moved", trigger_step=4, target_name="keys", destination_room="kitchen"),
    ]
    task = MULTI_TASKS[0].model_copy(update={"instruction": "Glasses, then keys.", "target_objects": ["glasses", "keys"]})
    outcome, verdict, _ = run_fsm(task, config)
    assert verdict.success, verdict.reason


def test_fsm_stops_safely_when_the_only_door_is_blocked():
    config = load_config()
    config.failure_injectors = [FailureInjector(failure_type="door_blocked", trigger_step=0, target_name="bedroom_door")]
    outcome, verdict, _ = run_fsm(SINGLE_TASKS[0], config)   # glasses are in the bedroom
    assert not verdict.success
    assert outcome.stop_reason == "done" and outcome.done_success_claim is False
    assert outcome.steps_used < 25
