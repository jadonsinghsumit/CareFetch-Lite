"""Behavioral tests for Step 2, separate from the existing schema tests."""

from dataclasses import FrozenInstanceError
from pathlib import Path

import pytest
from pydantic import ValidationError

from carefetch.schemas.tools import TOOL_CALL_ADAPTER, ToolResult
from carefetch.schemas.world import FailureInjector, WorldConfig
from carefetch.world import ApartmentWorld
from carefetch.world.sample import SCENARIOS, run_sample

CONFIG = Path(__file__).resolve().parents[1] / 'configs/example_world.json'


@pytest.fixture
def config():
    result = WorldConfig.model_validate_json(CONFIG.read_text())
    result.perception.detection_probability = 1
    result.perception.false_positive_probability = 0
    result.manipulation.grasp_success_probability = 1
    return result


def act(world, name, **args):
    return world.step(TOOL_CALL_ADAPTER.validate_python({'tool_name': name, 'arguments': args}))


def inject(config, kind, step, target, destination=None):
    config.failure_injectors.append(FailureInjector(
        failure_type=kind, trigger_step=step, target_name=target,
        destination_room=destination))


@pytest.mark.parametrize('scenario', SCENARIOS)
def test_scripted_sample(scenario):
    result = run_sample(scenario)
    assert result['passed']
    assert [r['step_number'] for r in result['trace']] == list(range(result['steps']))
    for raw in result['trace']:
        assert ToolResult.model_validate(raw).model_dump() == raw


@pytest.mark.parametrize('object_name', ['glasses', 'medicine', 'phone', 'water_bottle', 'tv_remote', 'keys'])
def test_fetch_each_example_object(config, object_name):
    world = ApartmentWorld(config)
    start = next(o.start_room for o in config.objects if o.name == object_name)
    assert act(world, 'goto', room_name=start).status == 'success'
    scan = act(world, 'scan_room')
    assert any(o.object_name == object_name and o.detected for o in scan.observations)
    pick = act(world, 'pick', object_name=object_name)
    assert pick.held_object == object_name
    assert world.debug_snapshot()['object_places'][object_name] == 'robot'
    act(world, 'goto', room_name=config.human_room)
    result = act(world, 'place', object_name=object_name, place_name='human')
    assert result.held_object is None
    assert world.debug_snapshot()['object_places'][object_name] == 'human'


def test_pick_absent_object_returns_negative_evidence_without_true_location(config):
    world = ApartmentWorld(config)
    result = act(world, 'pick', object_name='glasses')
    assert result.status == 'failure'
    assert result.observations[0].model_dump() == {
        'object_name': 'glasses', 'room_name': 'living_room', 'detected': False}
    assert 'bedroom' not in result.model_dump_json()
    assert world.public_state.held_object is None


def test_place_in_current_room_then_pick_again(config):
    world = ApartmentWorld(config)
    act(world, 'pick', object_name='phone')
    act(world, 'goto', room_name='kitchen')
    act(world, 'place', object_name='phone', place_name='kitchen')
    assert world.debug_snapshot()['object_places']['phone'] == 'kitchen'
    assert act(world, 'pick', object_name='phone').status == 'success'


@pytest.mark.parametrize('name,args', [
    ('goto', {'room_name': 'garage'}),
    ('pick', {'object_name': 'unknown'}),
    ('place', {'object_name': 'phone', 'place_name': 'human'}),
])
def test_invalid_preconditions_do_not_execute_or_consume_step(config, name, args):
    inject(config, 'object_moved', 0, 'glasses', 'kitchen')
    world = ApartmentWorld(config)
    before = world.debug_snapshot()
    with pytest.raises(ValueError):
        act(world, name, **args)
    assert world.debug_snapshot() == before


def test_holding_and_placement_preconditions(config):
    world = ApartmentWorld(config)
    act(world, 'pick', object_name='phone')
    with pytest.raises(ValueError):
        act(world, 'pick', object_name='tv_remote')
    with pytest.raises(ValueError):
        act(world, 'place', object_name='tv_remote', place_name='human')
    act(world, 'goto', room_name='kitchen')
    for place in ['human', 'bedroom', 'robot', 'garage']:
        with pytest.raises(ValueError):
            act(world, 'place', object_name='phone', place_name=place)
    assert world.public_state.held_object == 'phone'


def test_rejected_calls_count_toward_limit_and_injector_clock(config):
    inject(config, 'door_blocked', 0, 'bedroom_door')
    world = ApartmentWorld(config)
    result = world.record_rejection('fly', 'Unknown tool.')
    assert result.status == 'rejected' and result.step_number == 0
    assert world.public_state.step_number == 1
    assert not world.debug_snapshot()['door_states']['bedroom_door']
    assert act(world, 'goto', room_name='bedroom').status == 'failure'


def test_closed_path_is_atomic_and_has_no_movement(config):
    config.doors[0].is_open = False
    world = ApartmentWorld(config)
    before = world.debug_snapshot()
    result = act(world, 'goto', room_name='bedroom')
    after = world.debug_snapshot()
    assert result.status == 'failure'
    assert before['robot_cell'] == after['robot_cell']
    assert before['robot_room'] == after['robot_room']
    assert after['last_path'] == ()


def test_navigation_paths_are_adjacent_floor_or_open_door_cells(config):
    world = ApartmentWorld(config)
    cells = {(c.column, c.row) for r in config.rooms for c in r.floor_cells()}
    cells |= {(d.cell.column, d.cell.row) for d in config.doors}
    for room in config.rooms:
        assert act(world, 'goto', room_name=room.name).status == 'success'
        path = world.debug_snapshot()['last_path']
        assert path[-1] == (room.top_left.column, room.top_left.row)
        assert all(c in cells for c in path)
        assert all(abs(a[0]-b[0])+abs(a[1]-b[1]) == 1 for a,b in zip(path,path[1:]))


def test_same_room_navigation_and_initial_position(config):
    world = ApartmentWorld(config)
    act(world, 'goto', room_name='living_room')
    assert world.debug_snapshot()['last_path'] == ((0, 7),)


def test_scan_exact_probabilities_include_hits_and_misses(config):
    world = ApartmentWorld(config)
    obs = act(world, 'scan_room').observations
    assert len(obs) == 6
    assert {o.object_name for o in obs if o.detected} == {'phone', 'tv_remote'}
    config.perception.detection_probability = 0
    config.perception.false_positive_probability = 1
    world = ApartmentWorld(config)
    obs = act(world, 'scan_room').observations
    assert {o.object_name for o in obs if o.detected} == {'glasses', 'medicine', 'water_bottle', 'keys'}


def test_zero_grasp_probability_does_not_remove_object(config):
    config.manipulation.grasp_success_probability = 0
    world = ApartmentWorld(config)
    result = act(world, 'pick', object_name='phone')
    assert result.status == 'failure' and result.held_object is None
    assert world.debug_snapshot()['object_places']['phone'] == 'living_room'


def test_injectors_fire_before_target_step_once_in_config_order(config):
    inject(config, 'object_moved', 1, 'glasses', 'kitchen')
    inject(config, 'object_moved', 1, 'glasses', 'bathroom')
    world = ApartmentWorld(config)
    act(world, 'scan_room')
    assert world.debug_snapshot()['object_places']['glasses'] == 'bedroom'
    act(world, 'scan_room')
    assert world.debug_snapshot()['object_places']['glasses'] == 'bathroom'
    act(world, 'scan_room')
    assert len(world.debug_snapshot()['failure_events']) == 2


@pytest.mark.parametrize('delivered', [False, True])
def test_object_move_cannot_take_held_or_delivered_object(config, delivered):
    inject(config, 'object_moved', 2, 'phone', 'kitchen')
    world = ApartmentWorld(config)
    act(world, 'pick', object_name='phone')
    if delivered:
        act(world, 'place', object_name='phone', place_name='human')
    else:
        act(world, 'scan_room')
    act(world, 'scan_room')
    snap = world.debug_snapshot()
    assert snap['object_places']['phone'] == ('human' if delivered else 'robot')
    assert snap['failure_events'][0]['effect'] == 'skipped_held_or_delivered'


def test_failed_pick_waits_for_target_and_is_consumed_once(config):
    inject(config, 'failed_pick', 0, 'phone')
    world = ApartmentWorld(config)
    act(world, 'scan_room')
    act(world, 'pick', object_name='tv_remote')
    act(world, 'place', object_name='tv_remote', place_name='living_room')
    assert act(world, 'pick', object_name='phone').status == 'failure'
    assert act(world, 'pick', object_name='phone').status == 'success'


def test_false_sighting_waits_for_specified_room_then_expires(config):
    inject(config, 'false_observation', 0, 'glasses', 'kitchen')
    world = ApartmentWorld(config)
    act(world, 'scan_room')
    act(world, 'goto', room_name='kitchen')
    def glasses_seen():
        return next(o.detected for o in act(world, 'scan_room').observations if o.object_name == 'glasses')
    assert glasses_seen()
    assert not glasses_seen()
    assert world.debug_snapshot()['object_places']['glasses'] == 'bedroom'
    assert act(world, 'pick', object_name='glasses').status == 'failure'


def test_repeated_injectors_queue_instead_of_collapsing(config):
    for _ in range(2):
        inject(config, 'failed_pick', 0, 'phone')
        inject(config, 'false_observation', 0, 'glasses', 'living_room')
    world = ApartmentWorld(config)
    for _ in range(2):
        assert act(world, 'pick', object_name='phone').status == 'failure'
        assert any(o.object_name == 'glasses' and o.detected for o in act(world, 'scan_room').observations)
    assert act(world, 'pick', object_name='phone').status == 'success'
    assert not next(o.detected for o in act(world, 'scan_room').observations if o.object_name == 'glasses')


def test_human_callback_and_default_reply(config):
    world = ApartmentWorld(config, human_reply=lambda q: f'You asked: {q}')
    assert act(world, 'ask_human', question='Which item?').human_reply == 'You asked: Which item?'
    assert act(ApartmentWorld(config), 'ask_human', question='Where?').human_reply == "I don't know."


@pytest.mark.parametrize('success', [True, False])
def test_done_ends_without_treating_claim_as_delivery(config, success):
    world = ApartmentWorld(config)
    result = act(world, 'done', success=success, summary='Finished.')
    assert result.status == 'success'
    assert world.public_state.terminated
    assert 'human' not in world.debug_snapshot()['object_places'].values()
    assert world.debug_snapshot()['stop_reason'] == 'done'
    with pytest.raises(RuntimeError):
        act(world, 'scan_room')
    with pytest.raises(RuntimeError):
        world.record_rejection('fly', 'invalid')


def test_step_limit_accepts_exactly_25_calls(config):
    world = ApartmentWorld(config)
    for step in range(25):
        result = world.record_rejection('fly', 'invalid') if step % 2 else act(world, 'scan_room')
        assert result.step_number == step
        assert world.public_state.terminated == (step == 24)
    assert world.debug_snapshot()['stop_reason'] == 'step_limit'
    with pytest.raises(RuntimeError):
        act(world, 'scan_room')


def test_world_and_returned_snapshots_do_not_alias_caller_data(config):
    world = ApartmentWorld(config)
    config.objects[0].start_room = 'bedroom'
    snap = world.debug_snapshot()
    snap['object_places']['medicine'] = 'human'
    assert world.debug_snapshot()['object_places']['medicine'] == 'bathroom'
    with pytest.raises(FrozenInstanceError):
        world.public_state.robot_room = 'bedroom'


def test_reset_and_new_world_replay_noisy_episode_exactly(config):
    config.seed = -7
    config.perception.detection_probability = .67
    config.perception.false_positive_probability = .25
    config.manipulation.grasp_success_probability = .5
    inject(config, 'failed_pick', 1, 'phone')
    inject(config, 'object_moved', 3, 'glasses', 'kitchen')
    def episode(world):
        results = [act(world, 'scan_room').model_dump() for _ in range(4)]
        for _ in range(4):
            r = act(world, 'pick', object_name='phone')
            results.append(r.model_dump())
            if r.status == 'success':
                results.append(act(world, 'place', object_name='phone', place_name='living_room').model_dump())
        return results, world.debug_snapshot()
    world = ApartmentWorld(config)
    expected = episode(world)
    assert episode(ApartmentWorld(config)) == expected
    world.reset()
    assert episode(world) == expected


def test_probabilistic_rates_match_config_over_seeded_samples(config):
    config.perception.detection_probability = .8
    config.perception.false_positive_probability = .2
    config.manipulation.grasp_success_probability = .7
    hits = false_hits = grasps = 0
    n = 2000
    for seed in range(n):
        config.seed = seed
        world = ApartmentWorld(config)
        obs = {o.object_name: o.detected for o in act(world, 'scan_room').observations}
        hits += obs['phone']
        false_hits += obs['glasses']
        grasps += act(world, 'pick', object_name='phone').status == 'success'
    assert abs(hits/n - .8) < .04
    assert abs(false_hits/n - .2) < .04
    assert abs(grasps/n - .7) < .04


def test_absent_pick_consumes_armed_failure_for_that_object(config):
    inject(config, 'failed_pick', 0, 'glasses')
    world = ApartmentWorld(config)
    assert act(world, 'pick', object_name='glasses').status == 'failure'
    act(world, 'goto', room_name='bedroom')
    assert act(world, 'pick', object_name='glasses').status == 'success'


def test_single_empty_room_is_supported():
    config = WorldConfig.model_validate({
        'seed': 0, 'grid_width': 1, 'grid_height': 1,
        'rooms': [{'name': 'room', 'top_left': {'column': 0, 'row': 0}, 'width': 1, 'height': 1}],
        'robot_start_room': 'room', 'human_room': 'room',
    })
    world = ApartmentWorld(config)
    assert act(world, 'scan_room').observations == []
    assert act(world, 'goto', room_name='room').status == 'success'
    assert act(world, 'done', success=True, summary='Empty task.').status == 'success'


def test_done_on_final_step_retains_done_reason(config):
    world = ApartmentWorld(config)
    for _ in range(24):
        act(world, 'scan_room')
    assert act(world, 'done', success=False, summary='Stopping.').step_number == 24
    assert world.debug_snapshot()['stop_reason'] == 'done'


def test_reset_clears_holding_termination_and_pending_injections(config):
    inject(config, 'failed_pick', 0, 'glasses')
    inject(config, 'false_observation', 0, 'glasses', 'kitchen')
    world = ApartmentWorld(config)
    initial = world.debug_snapshot()
    act(world, 'pick', object_name='phone')
    act(world, 'done', success=False, summary='Stop.')
    world.reset()
    assert world.debug_snapshot() == initial


def test_all_room_routes_match_bfs_with_and_without_blocked_door(config):
    from collections import deque
    for blocked in (False, True):
        config.doors[0].is_open = not blocked
        walkable = {(c.column, c.row) for r in config.rooms for c in r.floor_cells()}
        walkable |= {(d.cell.column, d.cell.row) for d in config.doors if d.is_open}
        for start_room in config.rooms:
            for end_room in config.rooms:
                config.robot_start_room = start_room.name
                world = ApartmentWorld(config)
                start = (start_room.top_left.column, start_room.top_left.row)
                goal = (end_room.top_left.column, end_room.top_left.row)
                queue, seen, expected = deque([(start, 0)]), {start}, None
                while queue:
                    (x, y), distance = queue.popleft()
                    if (x, y) == goal:
                        expected = distance
                        break
                    for cell in ((x-1,y),(x+1,y),(x,y-1),(x,y+1)):
                        if cell in walkable and cell not in seen:
                            seen.add(cell)
                            queue.append((cell,distance+1))
                result = act(world, 'goto', room_name=end_room.name)
                if expected is None:
                    assert result.status == 'failure'
                else:
                    assert result.status == 'success'
                    assert len(world.debug_snapshot()['last_path']) - 1 == expected
