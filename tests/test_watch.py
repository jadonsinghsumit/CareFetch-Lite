"""Tests for the live demo command (python -m carefetch.runner.watch)."""

import os
import subprocess
import sys
from pathlib import Path

import pytest

from carefetch.runner.gate import load_gate_world
from carefetch.runner.watch import Painter, draw_map
from carefetch.world import ApartmentWorld

REPO_ROOT = Path(__file__).resolve().parents[1]


def run_watch(*options, remove_key=False):
    """Run the command exactly as a presenter would, and return (exit code, output)."""
    environment = dict(os.environ)
    if remove_key:
        environment.pop("GEMINI_API_KEY", None)
    completed = subprocess.run(
        [sys.executable, "-m", "carefetch.runner.watch", "--delay", "0", "--no-color", *options],
        cwd=REPO_ROOT, capture_output=True, text=True, env=environment, timeout=60)
    return completed.returncode, completed.stdout + completed.stderr


def test_default_run_shows_every_part_of_a_step():
    exit_code, output = run_watch()
    assert exit_code == 0
    for expected in ["Request : \"Could you bring me my glasses, please?\"", "─── Step 0", "Model proposes",
                     "Validator      : ✓ accepted", "World          : success", "Memory the model sees next",
                     "PASS - All requested objects delivered.", "invalid commands that reached the world 0"]:
        assert expected in output, expected
    assert "@" in output


def test_validator_demo_blocks_four_bad_commands():
    exit_code, output = run_watch("--validator-demo")
    assert exit_code == 0
    assert output.count("✗ BLOCKED") == 4
    assert "commands blocked by the validator 4" in output
    assert "invalid commands that reached the world 0" in output


def test_moved_object_shows_the_difference_between_b2_and_b3():
    request = ["--instruction", "Bring my keys and then my glasses", "--failure", "moved", "--no-noise"]
    _, b2_output = run_watch(*request, "--variant", "B2")
    _, b3_output = run_watch(*request, "--variant", "B3")
    for output in (b2_output, b3_output):
        assert "secretly moved from bedroom to bathroom" in output
        assert "glasses is not in this room." in output
        assert "PASS" in output
    # Right after the failed pick, B2 still trusts its old memory; B3 says it was wrong.
    b2_after_pick = b2_output.split("glasses is not in this room.")[1]
    b3_after_pick = b3_output.split("glasses is not in this room.")[1]
    assert "glasses: bedroom (last seen at step 2)" in b2_after_pick.split("─── Step")[0]
    assert "glasses: unknown; ruled out: bedroom (contradicted)" in b3_after_pick.split("─── Step")[0]
    assert "stale" in b3_output and "stale" not in b2_output


def test_false_sighting_is_caught_by_b3():
    exit_code, output = run_watch("--failure", "false_sighting", "--no-noise", "--variant", "B3")
    assert exit_code == 0
    assert "You see: glasses, phone, tv_remote." in output
    assert "ruled out: living_room (contradicted)" in output


def test_blocked_door_ends_safely_and_reports_failure():
    exit_code, output = run_watch("--failure", "blocked", "--no-noise")
    assert exit_code == 1
    assert "No open path to bedroom." in output and "FAIL" in output
    assert "invalid commands that reached the world 0" in output


@pytest.mark.parametrize("failure_name", ["failed_pick", "false_sighting", "moved"])
def test_every_failure_is_shown_to_the_audience(failure_name):
    _, output = run_watch("--failure", failure_name, "--no-noise", "--instruction", "Bring my keys and then my glasses")
    assert "⚡ Hidden event" in output and "the robot is not told" in output


def test_typed_impossible_request_is_refused():
    exit_code, output = run_watch("--instruction", "Please bring my car")
    assert exit_code == 0
    assert "Safely refused." in output


def test_gemini_without_a_key_gives_a_clean_message(tmp_path):
    exit_code, output = run_watch("--model", "gemini", remove_key=True)
    if (REPO_ROOT / ".env").exists():
        pytest.skip("a local .env is present, so the no-key path cannot be checked here")
    assert exit_code == 2 and "Setup problem" in output and "Traceback" not in output


def test_map_marks_robot_doors_and_true_object_places():
    config = load_gate_world()
    config.doors[0].is_open = False
    snapshot = ApartmentWorld(config).debug_snapshot()
    lines = draw_map(config, snapshot, Painter(use_color=False))
    assert len(lines) == config.grid_height
    grid = [line.split(" ") for line in lines]
    assert grid[7][0] == "@"                            # robot starts top-left of the living room
    assert grid[4][1] == "X"                            # the closed bedroom door
    assert "g" in "".join(grid[row][column] for row in range(4) for column in range(4))   # glasses in the bedroom


def test_piping_into_head_does_not_print_a_traceback():
    completed = subprocess.run(
        f'"{sys.executable}" -m carefetch.runner.watch --delay 0 --no-color | head -3',
        shell=True, cwd=REPO_ROOT, capture_output=True, text=True, timeout=60)
    assert "Traceback" not in completed.stderr
    assert completed.stdout.startswith("CareFetch Lite - live episode")
