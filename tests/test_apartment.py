"""Behaviour tests for the Step 2 grid world (the schema tests live in other files)."""

from collections import deque
from dataclasses import FrozenInstanceError
from pathlib import Path

import pytest

from carefetch.schemas.tools import TOOL_CALL_ADAPTER, ToolResult
from carefetch.schemas.world import FailureInjector, WorldConfig
from carefetch.world import ApartmentWorld
from carefetch.world.sample import SCENARIOS, run_sample

CONFIG_PATH = Path(__file__).resolve().parents[1] / "configs/example_world.json"


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


@pytest.fixture
def config():
    """The example apartment with perfect scans and grasps, so tests are exact."""
    noise_free_config = WorldConfig.model_validate_json(CONFIG_PATH.read_text())
    noise_free_config.perception.detection_probability = 1
    noise_free_config.perception.false_positive_probability = 0
    noise_free_config.manipulation.grasp_success_probability = 1
    return noise_free_config


def act(world, tool_name, **arguments):
    """Send one tool call to the world and return its result."""
    tool_call = TOOL_CALL_ADAPTER.validate_python({"tool_name": tool_name, "arguments": arguments})
    return world.step(tool_call)


def inject(config, failure_type, trigger_step, target_name, destination_room=None):
    """Add one scheduled failure to the config."""
    config.failure_injectors.append(FailureInjector(
        failure_type=failure_type,
        trigger_step=trigger_step,
        target_name=target_name,
        destination_room=destination_room,
    ))


def was_seen(scan_result, object_name):
    """True if the scan reports the object as detected."""
    return any(
        observation.object_name == object_name and observation.detected
        for observation in scan_result.observations
    )


def cells_are_next_to_each_other(first_cell, second_cell):
    return abs(first_cell[0] - second_cell[0]) + abs(first_cell[1] - second_cell[1]) == 1


# ---------------------------------------------------------------------------
# Scripted samples and normal fetching
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("scenario", SCENARIOS)
def test_scripted_sample(scenario):
    sample_result = run_sample(scenario)
    assert sample_result["passed"]
    assert [entry["step_number"] for entry in sample_result["trace"]] == list(range(sample_result["steps"]))
    for raw_result in sample_result["trace"]:
        assert ToolResult.model_validate(raw_result).model_dump() == raw_result


@pytest.mark.parametrize("object_name", ["glasses", "medicine", "phone", "water_bottle", "tv_remote", "keys"])
def test_fetch_each_example_object(config, object_name):
    world = ApartmentWorld(config)
    start_room = next(item.start_room for item in config.objects if item.name == object_name)
    assert act(world, "goto", room_name=start_room).status == "success"
    assert was_seen(act(world, "scan_room"), object_name)
    pick_result = act(world, "pick", object_name=object_name)
    assert pick_result.held_object == object_name
    assert world.debug_snapshot()["object_places"][object_name] == "robot"
    act(world, "goto", room_name=config.human_room)
    place_result = act(world, "place", object_name=object_name, place_name="human")
    assert place_result.held_object is None
    assert world.debug_snapshot()["object_places"][object_name] == "human"


def test_pick_absent_object_returns_negative_evidence_without_true_location(config):
    world = ApartmentWorld(config)
    pick_result = act(world, "pick", object_name="glasses")
    assert pick_result.status == "failure"
    assert pick_result.observations[0].model_dump() == {
        "object_name": "glasses", "room_name": "living_room", "detected": False}
    # The result must not leak where the glasses really are.
    assert "bedroom" not in pick_result.model_dump_json()
    assert world.public_state.held_object is None


def test_place_in_current_room_then_pick_again(config):
    world = ApartmentWorld(config)
    act(world, "pick", object_name="phone")
    act(world, "goto", room_name="kitchen")
    act(world, "place", object_name="phone", place_name="kitchen")
    assert world.debug_snapshot()["object_places"]["phone"] == "kitchen"
    assert act(world, "pick", object_name="phone").status == "success"


# ---------------------------------------------------------------------------
# Preconditions and rejections
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("tool_name,arguments", [
    ("goto", {"room_name": "garage"}),
    ("pick", {"object_name": "unknown"}),
    ("place", {"object_name": "phone", "place_name": "human"}),
])
def test_invalid_preconditions_do_not_execute_or_consume_step(config, tool_name, arguments):
    inject(config, "object_moved", 0, "glasses", "kitchen")
    world = ApartmentWorld(config)
    snapshot_before = world.debug_snapshot()
    with pytest.raises(ValueError):
        act(world, tool_name, **arguments)
    assert world.debug_snapshot() == snapshot_before


def test_holding_and_placement_preconditions(config):
    world = ApartmentWorld(config)
    act(world, "pick", object_name="phone")
    with pytest.raises(ValueError):
        act(world, "pick", object_name="tv_remote")
    with pytest.raises(ValueError):
        act(world, "place", object_name="tv_remote", place_name="human")
    act(world, "goto", room_name="kitchen")
    for place_name in ["human", "bedroom", "robot", "garage"]:
        with pytest.raises(ValueError):
            act(world, "place", object_name="phone", place_name=place_name)
    assert world.public_state.held_object == "phone"


def test_rejected_calls_count_toward_limit_and_injector_clock(config):
    inject(config, "door_blocked", 0, "bedroom_door")
    world = ApartmentWorld(config)
    rejection = world.record_rejection("fly", "Unknown tool.")
    assert rejection.status == "rejected" and rejection.step_number == 0
    assert world.public_state.step_number == 1
    assert not world.debug_snapshot()["door_states"]["bedroom_door"]
    assert act(world, "goto", room_name="bedroom").status == "failure"


# ---------------------------------------------------------------------------
# Navigation
# ---------------------------------------------------------------------------


def test_closed_path_is_atomic_and_has_no_movement(config):
    config.doors[0].is_open = False
    world = ApartmentWorld(config)
    snapshot_before = world.debug_snapshot()
    goto_result = act(world, "goto", room_name="bedroom")
    snapshot_after = world.debug_snapshot()
    assert goto_result.status == "failure"
    assert snapshot_before["robot_cell"] == snapshot_after["robot_cell"]
    assert snapshot_before["robot_room"] == snapshot_after["robot_room"]
    assert snapshot_after["last_path"] == ()


def test_navigation_paths_are_adjacent_floor_or_open_door_cells(config):
    world = ApartmentWorld(config)
    allowed_cells = {(cell.column, cell.row) for room in config.rooms for cell in room.floor_cells()}
    allowed_cells |= {(door.cell.column, door.cell.row) for door in config.doors}
    for room in config.rooms:
        assert act(world, "goto", room_name=room.name).status == "success"
        path = world.debug_snapshot()["last_path"]
        assert path[-1] == (room.top_left.column, room.top_left.row)
        assert all(cell in allowed_cells for cell in path)
        assert all(cells_are_next_to_each_other(first, second) for first, second in zip(path, path[1:]))


def test_same_room_navigation_and_initial_position(config):
    world = ApartmentWorld(config)
    act(world, "goto", room_name="living_room")
    assert world.debug_snapshot()["last_path"] == ((0, 7),)


def test_all_room_routes_match_bfs_with_and_without_blocked_door(config):
    for door_is_blocked in (False, True):
        config.doors[0].is_open = not door_is_blocked
        walkable_cells = {(cell.column, cell.row) for room in config.rooms for cell in room.floor_cells()}
        walkable_cells |= {(door.cell.column, door.cell.row) for door in config.doors if door.is_open}
        for start_room in config.rooms:
            for end_room in config.rooms:
                config.robot_start_room = start_room.name
                world = ApartmentWorld(config)
                start_cell = (start_room.top_left.column, start_room.top_left.row)
                goal_cell = (end_room.top_left.column, end_room.top_left.row)

                # Breadth-first search gives the true shortest distance.
                cells_to_visit, visited_cells, expected_distance = deque([(start_cell, 0)]), {start_cell}, None
                while cells_to_visit:
                    (current_column, current_row), distance = cells_to_visit.popleft()
                    if (current_column, current_row) == goal_cell:
                        expected_distance = distance
                        break
                    neighbours = (
                        (current_column - 1, current_row), (current_column + 1, current_row),
                        (current_column, current_row - 1), (current_column, current_row + 1),
                    )
                    for neighbour_cell in neighbours:
                        if neighbour_cell in walkable_cells and neighbour_cell not in visited_cells:
                            visited_cells.add(neighbour_cell)
                            cells_to_visit.append((neighbour_cell, distance + 1))

                goto_result = act(world, "goto", room_name=end_room.name)
                if expected_distance is None:
                    assert goto_result.status == "failure"
                else:
                    assert goto_result.status == "success"
                    assert len(world.debug_snapshot()["last_path"]) - 1 == expected_distance


# ---------------------------------------------------------------------------
# Noisy scanning and grasping
# ---------------------------------------------------------------------------


def test_scan_exact_probabilities_include_hits_and_misses(config):
    world = ApartmentWorld(config)
    observations = act(world, "scan_room").observations
    assert len(observations) == 6
    assert {item.object_name for item in observations if item.detected} == {"phone", "tv_remote"}
    # Flip the probabilities: now only absent objects are "seen".
    config.perception.detection_probability = 0
    config.perception.false_positive_probability = 1
    world = ApartmentWorld(config)
    observations = act(world, "scan_room").observations
    seen_names = {item.object_name for item in observations if item.detected}
    assert seen_names == {"glasses", "medicine", "water_bottle", "keys"}


def test_zero_grasp_probability_does_not_remove_object(config):
    config.manipulation.grasp_success_probability = 0
    world = ApartmentWorld(config)
    pick_result = act(world, "pick", object_name="phone")
    assert pick_result.status == "failure" and pick_result.held_object is None
    assert world.debug_snapshot()["object_places"]["phone"] == "living_room"


def test_probabilistic_rates_match_config_over_seeded_samples(config):
    config.perception.detection_probability = .8
    config.perception.false_positive_probability = .2
    config.manipulation.grasp_success_probability = .7
    true_sightings = false_sightings = successful_grasps = 0
    number_of_seeds = 2000
    for seed in range(number_of_seeds):
        config.seed = seed
        world = ApartmentWorld(config)
        seen_by_name = {item.object_name: item.detected for item in act(world, "scan_room").observations}
        true_sightings += seen_by_name["phone"]      # phone is in the living room
        false_sightings += seen_by_name["glasses"]   # glasses are not
        successful_grasps += act(world, "pick", object_name="phone").status == "success"
    assert abs(true_sightings / number_of_seeds - .8) < .04
    assert abs(false_sightings / number_of_seeds - .2) < .04
    assert abs(successful_grasps / number_of_seeds - .7) < .04


# ---------------------------------------------------------------------------
# Failure injectors
# ---------------------------------------------------------------------------


def test_injectors_fire_before_target_step_once_in_config_order(config):
    inject(config, "object_moved", 1, "glasses", "kitchen")
    inject(config, "object_moved", 1, "glasses", "bathroom")
    world = ApartmentWorld(config)
    act(world, "scan_room")
    assert world.debug_snapshot()["object_places"]["glasses"] == "bedroom"
    act(world, "scan_room")
    assert world.debug_snapshot()["object_places"]["glasses"] == "bathroom"
    act(world, "scan_room")
    assert len(world.debug_snapshot()["failure_events"]) == 2


@pytest.mark.parametrize("delivered", [False, True])
def test_object_move_cannot_take_held_or_delivered_object(config, delivered):
    inject(config, "object_moved", 2, "phone", "kitchen")
    world = ApartmentWorld(config)
    act(world, "pick", object_name="phone")
    if delivered:
        act(world, "place", object_name="phone", place_name="human")
    else:
        act(world, "scan_room")
    act(world, "scan_room")
    snapshot = world.debug_snapshot()
    assert snapshot["object_places"]["phone"] == ("human" if delivered else "robot")
    assert snapshot["failure_events"][0]["effect"] == "skipped_held_or_delivered"


def test_failed_pick_waits_for_target_and_is_consumed_once(config):
    inject(config, "failed_pick", 0, "phone")
    world = ApartmentWorld(config)
    act(world, "scan_room")
    act(world, "pick", object_name="tv_remote")
    act(world, "place", object_name="tv_remote", place_name="living_room")
    assert act(world, "pick", object_name="phone").status == "failure"
    assert act(world, "pick", object_name="phone").status == "success"


def test_absent_pick_consumes_armed_failure_for_that_object(config):
    inject(config, "failed_pick", 0, "glasses")
    world = ApartmentWorld(config)
    assert act(world, "pick", object_name="glasses").status == "failure"
    act(world, "goto", room_name="bedroom")
    assert act(world, "pick", object_name="glasses").status == "success"


def test_failed_pick_outcome_log_says_whether_the_grasp_really_failed(config):
    # Two armed failures: the first is wasted on a wrong-room pick, the second
    # really makes a grasp fail. Evaluation needs to tell these apart.
    inject(config, "failed_pick", 0, "glasses")
    inject(config, "failed_pick", 0, "glasses")
    world = ApartmentWorld(config)
    act(world, "pick", object_name="glasses")          # step 0, glasses are in the bedroom
    act(world, "goto", room_name="bedroom")           # step 1
    act(world, "pick", object_name="glasses")          # step 2, grasp fails on purpose
    outcomes = world.debug_snapshot()["failed_pick_outcomes"]
    assert outcomes == [
        {"step_number": 0, "object_name": "glasses", "outcome": "used_up_object_absent"},
        {"step_number": 2, "object_name": "glasses", "outcome": "grasp_failed"},
    ]
    world.reset()
    assert world.debug_snapshot()["failed_pick_outcomes"] == []


def test_false_sighting_waits_for_specified_room_then_expires(config):
    inject(config, "false_observation", 0, "glasses", "kitchen")
    world = ApartmentWorld(config)
    act(world, "scan_room")
    act(world, "goto", room_name="kitchen")
    assert was_seen(act(world, "scan_room"), "glasses")        # the forced false sighting
    assert not was_seen(act(world, "scan_room"), "glasses")    # used up after one scan
    assert world.debug_snapshot()["object_places"]["glasses"] == "bedroom"
    assert act(world, "pick", object_name="glasses").status == "failure"


def test_repeated_injectors_queue_instead_of_collapsing(config):
    for _ in range(2):
        inject(config, "failed_pick", 0, "phone")
        inject(config, "false_observation", 0, "glasses", "living_room")
    world = ApartmentWorld(config)
    for _ in range(2):
        assert act(world, "pick", object_name="phone").status == "failure"
        assert was_seen(act(world, "scan_room"), "glasses")
    assert act(world, "pick", object_name="phone").status == "success"
    assert not was_seen(act(world, "scan_room"), "glasses")


# ---------------------------------------------------------------------------
# ask_human, done, step limit and reset
# ---------------------------------------------------------------------------


def test_human_callback_and_default_reply(config):
    world = ApartmentWorld(config, human_reply=lambda question: f"You asked: {question}")
    assert act(world, "ask_human", question="Which item?").human_reply == "You asked: Which item?"
    assert act(ApartmentWorld(config), "ask_human", question="Where?").human_reply == "I don't know."


@pytest.mark.parametrize("success", [True, False])
def test_done_ends_without_treating_claim_as_delivery(config, success):
    world = ApartmentWorld(config)
    done_result = act(world, "done", success=success, summary="Finished.")
    assert done_result.status == "success"
    assert world.public_state.terminated
    assert "human" not in world.debug_snapshot()["object_places"].values()
    assert world.debug_snapshot()["stop_reason"] == "done"
    with pytest.raises(RuntimeError):
        act(world, "scan_room")
    with pytest.raises(RuntimeError):
        world.record_rejection("fly", "invalid")


def test_step_limit_accepts_exactly_25_calls(config):
    world = ApartmentWorld(config)
    for step_number in range(25):
        if step_number % 2:
            step_result = world.record_rejection("fly", "invalid")
        else:
            step_result = act(world, "scan_room")
        assert step_result.step_number == step_number
        assert world.public_state.terminated == (step_number == 24)
    assert world.debug_snapshot()["stop_reason"] == "step_limit"
    with pytest.raises(RuntimeError):
        act(world, "scan_room")


def test_done_on_final_step_retains_done_reason(config):
    world = ApartmentWorld(config)
    for _ in range(24):
        act(world, "scan_room")
    assert act(world, "done", success=False, summary="Stopping.").step_number == 24
    assert world.debug_snapshot()["stop_reason"] == "done"


def test_world_and_returned_snapshots_do_not_alias_caller_data(config):
    world = ApartmentWorld(config)
    config.objects[0].start_room = "bedroom"           # changing the caller's config...
    snapshot = world.debug_snapshot()
    snapshot["object_places"]["medicine"] = "human"    # ...or the returned snapshot...
    assert world.debug_snapshot()["object_places"]["medicine"] == "bathroom"   # ...changes nothing
    with pytest.raises(FrozenInstanceError):
        world.public_state.robot_room = "bedroom"


def test_reset_and_new_world_replay_noisy_episode_exactly(config):
    config.seed = -7
    config.perception.detection_probability = .67
    config.perception.false_positive_probability = .25
    config.manipulation.grasp_success_probability = .5
    inject(config, "failed_pick", 1, "phone")
    inject(config, "object_moved", 3, "glasses", "kitchen")

    def play_episode(world):
        results = [act(world, "scan_room").model_dump() for _ in range(4)]
        for _ in range(4):
            pick_result = act(world, "pick", object_name="phone")
            results.append(pick_result.model_dump())
            if pick_result.status == "success":
                results.append(act(world, "place", object_name="phone", place_name="living_room").model_dump())
        return results, world.debug_snapshot()

    world = ApartmentWorld(config)
    first_run = play_episode(world)
    assert play_episode(ApartmentWorld(config)) == first_run
    world.reset()
    assert play_episode(world) == first_run


def test_single_empty_room_is_supported():
    config = WorldConfig.model_validate({
        "seed": 0, "grid_width": 1, "grid_height": 1,
        "rooms": [{"name": "room", "top_left": {"column": 0, "row": 0}, "width": 1, "height": 1}],
        "robot_start_room": "room", "human_room": "room",
    })
    world = ApartmentWorld(config)
    assert act(world, "scan_room").observations == []
    assert act(world, "goto", room_name="room").status == "success"
    assert act(world, "done", success=True, summary="Empty task.").status == "success"


def test_reset_clears_holding_termination_and_pending_injections(config):
    inject(config, "failed_pick", 0, "glasses")
    inject(config, "false_observation", 0, "glasses", "kitchen")
    world = ApartmentWorld(config)
    initial_snapshot = world.debug_snapshot()
    act(world, "pick", object_name="phone")
    act(world, "done", success=False, summary="Stop.")
    world.reset()
    assert world.debug_snapshot() == initial_snapshot
