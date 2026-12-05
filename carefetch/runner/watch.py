"""Watch one episode live, step by step: the map, each action, the validator and the memory.

Made for demos: it shows the whole system working, not just a PASS line.
For every step it prints what the model proposed, whether the validator
accepted it, what happened in the world, a map of the apartment, and the
memory the model will see next. Hidden events (a failure being injected)
are shown to the audience but never to the robot.

Usage, from the repo root:
    python -m carefetch.runner.watch                                   # FSM fetches the glasses
    python -m carefetch.runner.watch --instruction "Bring my keys and then my glasses" \
        --failure moved --no-noise --variant B2                        # glasses moved; B2 memory
    (the same with --variant B3)                                       # B3 notices and says "look again"
    python -m carefetch.runner.watch --validator-demo                  # bad commands get blocked
    python -m carefetch.runner.watch --model gemini --failure moved    # live Gemini (key in .env)

Options: --task (a task id from configs/gate_tasks.json), --instruction "...",
--seed, --no-noise, --delay seconds between steps, --no-color.
"""

import argparse
import sys
import time
from pathlib import Path

from carefetch.agent.model_adapter import ModelAdapter, ScriptedModelAdapter
from carefetch.agent.settings import MissingApiKeyError
from carefetch.agent.task_agent import StepRecord, TaskAgent
from carefetch.baselines.fsm import find_requested_objects
from carefetch.belief.manager import BeliefManager
from carefetch.runner.episode import build_controller
from carefetch.runner.gate import load_gate_tasks, load_gate_world
from carefetch.schemas.world import FailureInjector, WorldConfig
from carefetch.tasks import Task, judge_episode
from carefetch.world import ApartmentWorld

REPO_ROOT = Path(__file__).resolve().parents[2]
FAILURE_CHOICES = ("none", "moved", "blocked", "failed_pick", "false_sighting")

# Short letters for objects on the map.
OBJECT_LETTERS = {"medicine": "m", "glasses": "g", "phone": "p", "water_bottle": "w", "tv_remote": "r", "keys": "k"}


class Painter:
    """Adds terminal colours, or nothing when colours are off."""

    def __init__(self, use_color: bool):
        self.use_color = use_color

    def paint(self, text: str, style: str) -> str:
        codes = {"bold": "1", "dim": "2", "red": "31", "green": "32", "yellow": "33", "blue": "34", "magenta": "35", "cyan": "36"}
        if not self.use_color:
            return text
        return f"\033[{codes[style]}m{text}\033[0m"


# ---------------------------------------------------------------------------
# Setting up the episode
# ---------------------------------------------------------------------------


def make_task(task_id: str, instruction: str | None, config: WorldConfig) -> Task:
    """Use a gate task, or build one from a typed instruction."""
    if instruction:
        targets = find_requested_objects(instruction, config.object_names())
        if not targets:
            return Task(task_id="typed_request", task_type="infeasible", instruction=instruction)
        task_type = "multi_step" if len(targets) > 1 else "single_step"
        return Task(task_id="typed_request", task_type=task_type, instruction=instruction, target_objects=targets)
    tasks_by_id = {task.task_id: task for task in load_gate_tasks()}
    if task_id not in tasks_by_id:
        raise SystemExit(f"Unknown task '{task_id}'. Choose from: {', '.join(tasks_by_id)}")
    return tasks_by_id[task_id]


def add_failure(config: WorldConfig, failure_name: str, target_objects: list[str]) -> str:
    """Schedule one failure for the demo. Returns a description for the audience.

    "moved" aims at the LAST requested object and fires at step 5: with a
    two-object request the robot usually sees that object while searching for
    the first one, so its memory goes stale. That is where B2 and B3 differ.
    The other failures aim at the first requested object.
    """
    if failure_name == "none" or not target_objects:
        return "none"
    target_object = target_objects[-1] if failure_name == "moved" else target_objects[0]
    start_room = next(item.start_room for item in config.objects if item.name == target_object)
    other_rooms = [room.name for room in config.rooms if room.name not in (start_room, config.human_room)]
    if failure_name == "moved":
        destination = other_rooms[0]   # a room the robot has usually searched already
        config.failure_injectors = [FailureInjector(failure_type="object_moved", trigger_step=5,
                                                    target_name=target_object, destination_room=destination)]
        return f"at step 5, {target_object} is secretly moved from {start_room} to {destination}"
    if failure_name == "blocked":
        door = next(door for door in config.doors if start_room in (door.room_a, door.room_b))
        config.failure_injectors = [FailureInjector(failure_type="door_blocked", trigger_step=0, target_name=door.name)]
        return f"from the start, {door.name} (the way into {start_room}) is closed"
    if failure_name == "failed_pick":
        config.failure_injectors = [FailureInjector(failure_type="failed_pick", trigger_step=0, target_name=target_object)]
        return f"the first grasp of {target_object} slips"
    # Agents usually scan the room they start in first (the person's room), so a
    # fake sighting there shows up straight away.
    wrong_room = config.human_room if start_room != config.human_room else other_rooms[0]
    config.failure_injectors = [FailureInjector(failure_type="false_observation", trigger_step=0,
                                                target_name=target_object, destination_room=wrong_room)]
    return f"the next scan of {wrong_room} wrongly reports {target_object} there"


def validator_demo_model(task: Task, config: WorldConfig) -> ScriptedModelAdapter:
    """A scripted 'model' that tries four bad commands, then fetches the object properly."""
    target = task.target_objects[0]
    start_room = next(item.start_room for item in config.objects if item.name == target)
    return ScriptedModelAdapter([
        ("fly", {"to": "kitchen"}),                                        # not one of the six tools
        ("goto", {"room_name": "garage"}),                                 # no such room
        ("place", {"object_name": target, "place_name": "human"}),         # not holding it yet
        ("pick", {"object_name": target, "force": "maximum"}),             # invented argument
        ("goto", {"room_name": start_room}),
        ("scan_room", {}),
        ("pick", {"object_name": target}),
        ("goto", {"room_name": config.human_room}),
        ("place", {"object_name": target, "place_name": "human"}),
        ("done", {"success": True, "summary": f"Delivered {target}."}),
    ])


# ---------------------------------------------------------------------------
# Drawing
# ---------------------------------------------------------------------------


def draw_map(config: WorldConfig, snapshot: dict, painter: Painter) -> list[str]:
    """The apartment as text: '.' floor, '#' wall, '/' open door, 'X' closed door, '@' robot, letters = objects."""
    cells = [["#"] * config.grid_width for _ in range(config.grid_height)]
    for room in config.rooms:
        for floor_cell in room.floor_cells():
            cells[floor_cell.row][floor_cell.column] = "."
    for door in config.doors:
        door_is_open = snapshot["door_states"][door.name]
        cells[door.cell.row][door.cell.column] = "/" if door_is_open else "X"
    # Objects: place each object's letter on the next free floor cell of its true room (left to right).
    for object_name, place in snapshot["object_places"].items():
        if place in config.room_names():
            room = config.room_by_name(place)
            for floor_cell in reversed(room.floor_cells()):
                if cells[floor_cell.row][floor_cell.column] == ".":
                    cells[floor_cell.row][floor_cell.column] = OBJECT_LETTERS.get(object_name, "o")
                    break
    robot_column, robot_row = snapshot["robot_cell"]
    cells[robot_row][robot_column] = "@"

    styled_lines = []
    for row in cells:
        styled_cells = []
        for character in row:
            if character == "@":
                styled_cells.append(painter.paint("@", "red"))
            elif character == "#":
                styled_cells.append(painter.paint("#", "dim"))
            elif character == "X":
                styled_cells.append(painter.paint("X", "red"))
            elif character == "/":
                styled_cells.append(painter.paint("/", "green"))
            elif character == ".":
                styled_cells.append(painter.paint(".", "dim"))
            else:
                styled_cells.append(painter.paint(character, "yellow"))
        styled_lines.append(" ".join(styled_cells))
    return styled_lines


def describe_call(tool_name: str | None, arguments: dict | None) -> str:
    if not tool_name:
        return "(no tool call)"
    argument_text = ", ".join(f'{key}="{value}"' if isinstance(value, str) else f"{key}={value}"
                              for key, value in (arguments or {}).items())
    return f"{tool_name}({argument_text})"


def print_step(record: StepRecord, world: ApartmentWorld, config: WorldConfig, painter: Painter,
               events_already_shown: int, delay_seconds: float) -> int:
    """Print one step. Returns how many hidden events have been shown so far."""
    snapshot = world.debug_snapshot()
    print(painter.paint(f"\n─── Step {record.step_number} " + "─" * 44, "blue"))
    print(f" Model proposes : {painter.paint(describe_call(record.proposed_tool, record.proposed_arguments), 'bold')}")
    if record.accepted:
        print(f" Validator      : {painter.paint('✓ accepted', 'green')}")
    else:
        print(f" Validator      : {painter.paint('✗ BLOCKED', 'red')} - {record.validator_message}")
    status = record.result["status"]
    status_style = {"success": "green", "failure": "yellow", "rejected": "red"}[status]
    print(f" World          : {painter.paint(status, status_style)} - {record.result['message']}")

    for event in snapshot["failure_events"][events_already_shown:]:
        print(painter.paint(f" ⚡ Hidden event  : {event['failure_type']} on {event['target_name']} "
                            f"({event['effect']}) - the robot is not told", "magenta"))
    events_already_shown = len(snapshot["failure_events"])

    holding = snapshot["held_object"] or "nothing"
    map_lines = draw_map(config, snapshot, painter)
    side_notes = [f"robot in  {snapshot['robot_room']}", f"holding   {holding}", "",
                  "@ robot   / door   X closed", "letters = true object places", "(audience view only)"]
    for line_index, map_line in enumerate(map_lines):
        note = side_notes[line_index] if line_index < len(side_notes) else ""
        print(f"   {map_line}    {painter.paint(note, 'dim')}")

    print(" Memory the model sees next:")
    for memory_line in record.memory_text.splitlines():
        style = "red" if ("contradicted" in memory_line or "Check again" in memory_line) else "cyan"
        print("   " + painter.paint(memory_line, style))
    if delay_seconds > 0:
        time.sleep(delay_seconds)
    return events_already_shown


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------


def watch_episode(task: Task, config: WorldConfig, model_adapter: ModelAdapter, model_name: str, variant: str,
                  seed: int, failure_text: str, delay_seconds: float, painter: Painter) -> bool:
    config.seed = seed
    world = ApartmentWorld(config, human_reply=lambda question: task.human_answer)
    agent = TaskAgent(model_adapter, belief_tracker=BeliefManager(variant, config))

    print(painter.paint("CareFetch Lite - live episode", "bold"))
    print(f" Request : \"{task.instruction}\"")
    print(f" Agent   : {model_name}   Memory: {variant}   World seed: {seed}")
    print(f" Failure : {failure_text}" + ("  (hidden from the robot)" if failure_text != "none" else ""))
    print(" Starting map:")
    for map_line in draw_map(config, world.debug_snapshot(), painter):
        print("   " + map_line)
    if delay_seconds > 0:
        time.sleep(delay_seconds)

    shown_events = [0]

    def on_step(record: StepRecord) -> None:
        shown_events[0] = print_step(record, world, config, painter, shown_events[0], delay_seconds)

    outcome = agent.run_episode(world, config, task.instruction, on_step=on_step)
    verdict = judge_episode(task, world.debug_snapshot()["object_places"],
                            outcome.done_success_claim, outcome.questions_asked)
    print(painter.paint("\n═══ Result " + "═" * 44, "blue"))
    label = painter.paint("PASS", "green") if verdict.success else painter.paint("FAIL", "red")
    print(f" {label} - {verdict.reason}")
    print(f" steps used {outcome.steps_used} · commands blocked by the validator {outcome.rejected_calls} · "
          f"invalid commands that reached the world {outcome.invalid_calls_reached_world}")
    if outcome.done_summary:
        print(f" Agent's summary: \"{outcome.done_summary}\"")
    if outcome.error_message:
        print(f" Model error: {outcome.error_message[:300]}")
    return verdict.success


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", choices=["fsm", "gemini", "relay"], default="fsm")
    parser.add_argument("--task", default="gate_1_glasses", help="A task id from configs/gate_tasks.json.")
    parser.add_argument("--instruction", default=None, help="Type your own request instead of a gate task.")
    parser.add_argument("--variant", choices=["B1", "B2", "B3"], default="B3")
    parser.add_argument("--failure", choices=FAILURE_CHOICES, default="none")
    parser.add_argument("--seed", type=int, default=101)
    parser.add_argument("--no-noise", action="store_true",
                        help="Perfect scans and grasps, so only the injected failure can go wrong.")
    parser.add_argument("--delay", type=float, default=1.0, help="Seconds to pause after each step.")
    parser.add_argument("--validator-demo", action="store_true",
                        help="A scripted model tries 4 bad commands first, so you can see them blocked.")
    parser.add_argument("--no-color", action="store_true")
    options = parser.parse_args()

    painter = Painter(use_color=not options.no_color and sys.stdout.isatty())
    config = load_gate_world()
    if options.no_noise:
        config.perception.detection_probability = 1.0
        config.perception.false_positive_probability = 0.0
        config.manipulation.grasp_success_probability = 1.0
    task = make_task(options.task, options.instruction, config)
    first_target = task.target_objects[0] if task.target_objects else None
    failure_text = add_failure(config, options.failure, task.target_objects)

    if options.validator_demo:
        if first_target is None:
            raise SystemExit("The validator demo needs a request that names an object.")
        model_adapter, model_name = validator_demo_model(task, config), "scripted (validator demo)"
    else:
        try:
            model_adapter = build_controller(options.model, task, config, REPO_ROOT / "runs" / "watch_relay")
        except MissingApiKeyError as error:
            print(f"Setup problem: {error}", file=sys.stderr)
            return 2
        model_name = options.model

    passed = watch_episode(task, config, model_adapter, model_name, options.variant, options.seed,
                           failure_text, options.delay, painter)
    return 0 if passed else 1


if __name__ == "__main__":
    try:
        sys.exit(main())
    except BrokenPipeError:
        # The output was piped into something that stopped reading early (like `head`).
        # That is not an error for a viewer, so exit quietly.
        sys.stderr.close()
        sys.exit(0)
