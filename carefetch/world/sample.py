"""Run scripted Step 2 samples without an LLM: python -m carefetch.world.sample."""

import argparse
import json
from pathlib import Path

from carefetch.schemas.tools import TOOL_CALL_ADAPTER
from carefetch.schemas.world import FailureInjector, WorldConfig
from carefetch.world import ApartmentWorld

CONFIG_PATH = Path(__file__).resolve().parents[2] / "configs" / "example_world.json"
SCENARIOS = ("fetch", "moved", "blocked", "failed_pick", "false_observation")


def run_sample(scenario: str, config_path: Path = CONFIG_PATH) -> dict:
    """Return a trace and ground truth for a checked sample, not an experiment."""
    # --- Load the apartment and isolate the selected failure ---

    if scenario not in SCENARIOS:
        raise ValueError(f"Unknown sample: {scenario}")
    config = WorldConfig.model_validate_json(config_path.read_text())
    # Deliberately isolate injected failures from ordinary random misses/grasps.
    config.perception.detection_probability = 1.0
    config.perception.false_positive_probability = 0.0
    config.manipulation.grasp_success_probability = 1.0
    injectors = {
        "moved": {
            "failure_type": "object_moved",
            "trigger_step": 1,
            "target_name": "glasses",
            "destination_room": "kitchen",
        },
        "blocked": {
            "failure_type": "door_blocked",
            "trigger_step": 0,
            "target_name": "bedroom_door",
        },
        "failed_pick": {
            "failure_type": "failed_pick",
            "trigger_step": 1,
            "target_name": "glasses",
        },
        "false_observation": {
            "failure_type": "false_observation",
            "trigger_step": 0,
            "target_name": "glasses",
            "destination_room": "living_room",
        },
    }
    if scenario in injectors:
        config.failure_injectors = [FailureInjector(**injectors[scenario])]
    else:
        config.failure_injectors = []
    world = ApartmentWorld(config)
    trace = []

    def action(name, expected="success", **arguments):
        call = TOOL_CALL_ADAPTER.validate_python({
            "tool_name": name,
            "arguments": arguments,
        })
        result = world.step(call)
        if result.status != expected:
            raise AssertionError(f"{scenario}: expected {expected}, got {result}")
        trace.append(result.model_dump())
        return result

    # --- Run the scripted actions and check the outcome ---

    if scenario == "blocked":
        action("goto", expected="failure", room_name="bedroom")
        action("done", success=False, summary="Bedroom is unreachable; stopped safely.")
        passed = world.debug_snapshot()["object_places"]["glasses"] == "bedroom"
    else:
        if scenario == "false_observation":
            scan = action("scan_room")
            if not any(o.object_name == "glasses" and o.detected for o in scan.observations):
                raise AssertionError("Forced sighting missing")
            action("pick", expected="failure", object_name="glasses")
        action("goto", room_name="bedroom")
        action("scan_room")
        if scenario == "moved":
            action("pick", expected="failure", object_name="glasses")
            action("goto", room_name="kitchen")
            action("scan_room")
        if scenario == "failed_pick":
            action("pick", expected="failure", object_name="glasses")
        action("pick", object_name="glasses")
        action("goto", room_name="living_room")
        action("place", object_name="glasses", place_name="human")
        action("done", success=True, summary="Delivered the glasses.")
        passed = world.debug_snapshot()["object_places"]["glasses"] == "human"
    if not passed:
        raise AssertionError(f"Ground-truth check failed: {scenario}")
    return {
        "scenario": scenario,
        "passed": passed,
        "steps": len(trace),
        "trace": trace,
        "ground_truth": world.debug_snapshot(),
    }


def main() -> None:
    """Read terminal options, run the selected samples and print their results."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scenario", choices=(*SCENARIOS, "all"), default="all")
    parser.add_argument("--trace", action="store_true", help="Print full JSON traces and ground truth")
    args = parser.parse_args()
    scenarios = SCENARIOS if args.scenario == "all" else (args.scenario,)
    for scenario in scenarios:
        result = run_sample(scenario)
        if args.trace:
            print(json.dumps(result, sort_keys=True))
        else:
            print(f"PASS {scenario}: {result['steps']} steps")


if __name__ == "__main__":
    main()
