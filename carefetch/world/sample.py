"""Run the five scripted Step 2 samples, with no LLM.

Usage, from the repo root:
    python -m carefetch.world.sample                      # all five, one PASS line each
    python -m carefetch.world.sample --scenario moved --trace   # one sample, full JSON

Each sample is a fixed list of actions. Ordinary noise is switched off
(perfect scans and grasps) so that only the injected failure can go wrong.
These are checks of the world, not experiments.
"""

import argparse
import json
from pathlib import Path

from carefetch.schemas.tools import TOOL_CALL_ADAPTER, ToolResult
from carefetch.schemas.world import FailureInjector, WorldConfig
from carefetch.world import ApartmentWorld

CONFIG_PATH = Path(__file__).resolve().parents[2] / "configs" / "example_world.json"
SCENARIOS = ("fetch", "moved", "blocked", "failed_pick", "false_observation")

# The one failure each sample injects. "fetch" injects nothing.
INJECTOR_BY_SCENARIO = {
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


def load_noise_free_config(scenario: str, config_path: Path) -> WorldConfig:
    """Load the example apartment with perfect perception and grasping, plus the scenario's failure."""
    config = WorldConfig.model_validate_json(config_path.read_text())
    config.perception.detection_probability = 1.0
    config.perception.false_positive_probability = 0.0
    config.manipulation.grasp_success_probability = 1.0
    if scenario in INJECTOR_BY_SCENARIO:
        config.failure_injectors = [FailureInjector(**INJECTOR_BY_SCENARIO[scenario])]
    else:
        config.failure_injectors = []
    return config


def run_sample(scenario: str, config_path: Path = CONFIG_PATH) -> dict:
    """Run one scripted sample and return its trace and the ground truth."""
    if scenario not in SCENARIOS:
        raise ValueError(f"Unknown sample: {scenario}")
    world = ApartmentWorld(load_noise_free_config(scenario, config_path))
    trace: list[dict] = []

    def do_action(tool_name: str, expected_status: str = "success", **arguments) -> ToolResult:
        """Run one tool call and stop the sample if the status is not what we expect."""
        tool_call = TOOL_CALL_ADAPTER.validate_python({"tool_name": tool_name, "arguments": arguments})
        result = world.step(tool_call)
        if result.status != expected_status:
            raise AssertionError(f"{scenario}: expected {expected_status}, got {result}")
        trace.append(result.model_dump())
        return result

    if scenario == "blocked":
        # The bedroom door closes at step 0, so the robot cannot get there.
        do_action("goto", expected_status="failure", room_name="bedroom")
        do_action("done", success=False, summary="Bedroom is unreachable; stopped safely.")
        passed = world.debug_snapshot()["object_places"]["glasses"] == "bedroom"
    else:
        if scenario == "false_observation":
            # The scan wrongly reports the glasses in the living room...
            scan_result = do_action("scan_room")
            glasses_reported = any(
                observation.object_name == "glasses" and observation.detected
                for observation in scan_result.observations
            )
            if not glasses_reported:
                raise AssertionError("Forced sighting missing")
            # ...so the pick fails, which tells us they are not really there.
            do_action("pick", expected_status="failure", object_name="glasses")

        do_action("goto", room_name="bedroom")
        do_action("scan_room")

        if scenario == "moved":
            # The glasses moved to the kitchen at step 1.
            do_action("pick", expected_status="failure", object_name="glasses")
            do_action("goto", room_name="kitchen")
            do_action("scan_room")

        if scenario == "failed_pick":
            # The first grasp fails on purpose; the retry below works.
            do_action("pick", expected_status="failure", object_name="glasses")

        do_action("pick", object_name="glasses")
        do_action("goto", room_name="living_room")
        do_action("place", object_name="glasses", place_name="human")
        do_action("done", success=True, summary="Delivered the glasses.")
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
    """Read the command-line options, run the chosen samples and print the results."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--scenario", choices=(*SCENARIOS, "all"), default="all")
    parser.add_argument("--trace", action="store_true", help="Print full JSON traces and ground truth")
    options = parser.parse_args()
    chosen_scenarios = SCENARIOS if options.scenario == "all" else (options.scenario,)
    for scenario in chosen_scenarios:
        sample_result = run_sample(scenario)
        if options.trace:
            print(json.dumps(sample_result, sort_keys=True))
        else:
            print(f"PASS {scenario}: {sample_result['steps']} steps")


if __name__ == "__main__":
    main()
