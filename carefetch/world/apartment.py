"""The grid-world apartment: it holds the true state and carries out tool calls.

Run the scripted samples with:  python -m carefetch.world.sample

Who may see what:
    * public_state     -> safe for the validator and the agent (no object locations).
    * debug_snapshot() -> the full truth, for tests, evaluation and the demo only.
                          Never put it in an agent prompt.
"""

from collections import Counter
from collections.abc import Callable
from dataclasses import dataclass

import numpy as np

from carefetch.schemas.common import HUMAN_PLACE_NAME, ROBOT_PLACE_NAME
from carefetch.schemas.tools import TOOL_CALL_ADAPTER, Observation, ToolCall, ToolResult
from carefetch.schemas.world import WorldConfig
from carefetch.world.navigation import Cell, astar


@dataclass(frozen=True)
class PublicState:
    """What the validator may know about the world. It never includes object locations."""

    robot_room: str
    held_object: str | None
    step_number: int
    terminated: bool


def default_human_reply(question: str) -> str:
    """The person's answer when no reply function is given."""
    return "I don't know."


class ApartmentWorld:
    """Carry out tool calls that the Step 3 validator has already accepted.

    If a call breaks a precondition anyway, step() raises ValueError and the
    step counter does not move. For a call the validator rejects, use
    record_rejection() instead: it uses up one step without changing the world.
    See docs/world.md for the full rules.
    """

    MAX_STEPS = 25

    # ------------------------------------------------------------------
    # Setup and episode reset
    # ------------------------------------------------------------------

    def __init__(self, config: WorldConfig, human_reply: Callable[[str], str] | None = None):
        # Keep a private copy so later changes to the caller's config cannot
        # change this world in the middle of an episode.
        self._config = WorldConfig.model_validate_json(config.model_dump_json())
        self._human_reply = human_reply or default_human_reply
        # Every floor cell of every room. Doors are added later, if open.
        self._floor_cells: set[Cell] = {
            (floor_cell.column, floor_cell.row)
            for room in self._config.rooms
            for floor_cell in room.floor_cells()
        }
        self.reset()

    def reset(self) -> PublicState:
        """Start a fresh episode: initial positions and a fresh seeded random stream."""
        # Configs allow negative seeds, but NumPy needs a non-negative one.
        self._random_generator = np.random.default_rng(self._config.seed % (2**64))

        # The robot starts on the top-left floor cell of its start room.
        self._robot_room = self._config.robot_start_room
        start_cell = self._config.room_by_name(self._robot_room).top_left
        self._robot_cell: Cell = (start_cell.column, start_cell.row)
        self._held_object: str | None = None

        # Where each object really is: a room name, "robot" or "human".
        self._object_places = {
            world_object.name: world_object.start_room for world_object in self._config.objects
        }
        self._door_is_open = {door.name: door.is_open for door in self._config.doors}

        self._step_number = 0
        self._terminated = False
        self._stop_reason: str | None = None

        # Failures that were armed by an injector and wait for the right action.
        self._armed_failed_picks: Counter[str] = Counter()
        self._armed_false_observations: list[tuple[str, str]] = []  # (object, room)

        # Logs for evaluation (never shown to the agent).
        self._failure_events: list[dict] = []
        self._failed_pick_outcomes: list[dict] = []
        self._last_path: tuple[Cell, ...] = ()
        return self.public_state

    # ------------------------------------------------------------------
    # Public state and developer diagnostics
    # ------------------------------------------------------------------

    @property
    def public_state(self) -> PublicState:
        return PublicState(self._robot_room, self._held_object, self._step_number, self._terminated)

    def debug_snapshot(self) -> dict:
        """The full ground truth, for tests, evaluation and the demo. Never for the agent."""
        return {
            "robot_room": self._robot_room,
            "robot_cell": self._robot_cell,
            "held_object": self._held_object,
            "object_places": dict(self._object_places),
            "door_states": dict(self._door_is_open),
            "step_number": self._step_number,
            "terminated": self._terminated,
            "stop_reason": self._stop_reason,
            "last_path": self._last_path,
            "failure_events": [dict(event) for event in self._failure_events],
            # Says whether each armed failed pick really caused a failed grasp,
            # or was used up by a pick in a room where the object was absent.
            "failed_pick_outcomes": [dict(outcome) for outcome in self._failed_pick_outcomes],
            "pending_failed_picks": dict(self._armed_failed_picks),
            "pending_false_observations": list(self._armed_false_observations),
        }

    # ------------------------------------------------------------------
    # Carry out one action, or record a validator rejection
    # ------------------------------------------------------------------

    def step(self, call: ToolCall) -> ToolResult:
        """Carry out one accepted tool call and return its result."""
        self._stop_if_episode_ended()
        # Check the call against the schema again. This also protects scripted
        # callers that build call objects by hand.
        call = TOOL_CALL_ADAPTER.validate_python(call.model_dump())
        self._check_preconditions(call)
        self._start_step()

        if call.tool_name == "goto":
            status, message = self._do_goto(call.arguments.room_name)
            return self._finish_step(call.tool_name, status, message)

        if call.tool_name == "scan_room":
            observations = self._scan_current_room()
            seen_names = [observation.object_name for observation in observations if observation.detected]
            message = "You see: " + (", ".join(seen_names) if seen_names else "nothing") + "."
            return self._finish_step(call.tool_name, "success", message, observations=observations)

        if call.tool_name == "pick":
            status, message, observations = self._do_pick(call.arguments.object_name)
            return self._finish_step(call.tool_name, status, message, observations=observations)

        if call.tool_name == "place":
            object_name, place_name = call.arguments.object_name, call.arguments.place_name
            self._object_places[object_name] = place_name
            self._held_object = None
            return self._finish_step(call.tool_name, "success", f"Placed {object_name} at {place_name}.")

        if call.tool_name == "ask_human":
            reply_text = str(self._human_reply(call.arguments.question))
            return self._finish_step(call.tool_name, "success", "The person replied.", human_reply=reply_text)

        # The only tool left is "done". It records what the agent claims;
        # evaluation checks the real outcome with debug_snapshot().
        self._terminated, self._stop_reason = True, "done"
        return self._finish_step(call.tool_name, "success", call.arguments.summary)

    def record_rejection(self, tool_name: str, message: str) -> ToolResult:
        """Use up one step for a call the validator rejected, without running it."""
        self._stop_if_episode_ended()
        self._start_step()
        return self._finish_step(tool_name, "rejected", message)

    # ------------------------------------------------------------------
    # The three actions that need more than a line or two
    # ------------------------------------------------------------------

    def _do_goto(self, destination_room: str) -> tuple[str, str]:
        """Walk to the top-left cell of a room. Returns (status, message)."""
        destination_corner = self._config.room_by_name(destination_room).top_left
        goal_cell = (destination_corner.column, destination_corner.row)
        path = astar(self._robot_cell, goal_cell, self._walkable_cells())
        if path is None:
            # The robot does not move.
            return "failure", f"No open path to {destination_room}."
        self._last_path = path
        self._robot_cell, self._robot_room = path[-1], destination_room
        return "success", f"Arrived in {destination_room}."

    def _do_pick(self, object_name: str) -> tuple[str, str, list[Observation]]:
        """Try to pick an object. Returns (status, message, observations).

        Order matters for repeatable results: an armed failed pick is used up
        first, even if the object turns out to be absent; the random grasp
        draw only happens when the object is present and no failure is armed.
        """
        failure_is_armed = self._armed_failed_picks[object_name] > 0
        if failure_is_armed:
            self._armed_failed_picks[object_name] -= 1
            if self._armed_failed_picks[object_name] == 0:
                del self._armed_failed_picks[object_name]

        object_is_here = self._object_places[object_name] == self._robot_room

        if not object_is_here:
            if failure_is_armed:
                self._log_failed_pick_outcome(object_name, "used_up_object_absent")
            # Tell the agent it is not here, without saying where it really is.
            not_here = Observation(object_name=object_name, room_name=self._robot_room, detected=False)
            return "failure", f"{object_name} is not in this room.", [not_here]

        if failure_is_armed:
            self._log_failed_pick_outcome(object_name, "grasp_failed")
            return "failure", f"Could not grasp {object_name}.", []

        grasp_draw = self._random_generator.random()
        if grasp_draw >= self._config.manipulation.grasp_success_probability:
            return "failure", f"Could not grasp {object_name}.", []

        self._held_object = object_name
        self._object_places[object_name] = ROBOT_PLACE_NAME
        return "success", f"Picked up {object_name}.", []

    def _scan_current_room(self) -> list[Observation]:
        """Report every object as seen or not seen, with noise.

        One random draw per object, always in config order, so the same seed
        always gives the same scan results.
        """
        observations = []
        for world_object in self._config.objects:
            object_is_here = self._object_places[world_object.name] == self._robot_room
            if object_is_here:
                chance_of_seeing = self._config.perception.detection_probability
            else:
                chance_of_seeing = self._config.perception.false_positive_probability
            detected = bool(self._random_generator.random() < chance_of_seeing)

            # An armed false observation forces a sighting in its room, once.
            forced_sighting = (world_object.name, self._robot_room)
            if forced_sighting in self._armed_false_observations:
                self._armed_false_observations.remove(forced_sighting)
                detected = True

            observations.append(
                Observation(object_name=world_object.name, room_name=self._robot_room, detected=detected)
            )
        return observations

    # ------------------------------------------------------------------
    # Preconditions and step bookkeeping
    # ------------------------------------------------------------------

    def _stop_if_episode_ended(self) -> None:
        if self._terminated:
            raise RuntimeError("Episode ended; call reset() before another action.")

    def _check_preconditions(self, call: ToolCall) -> None:
        """Last safety net. The Step 3 validator should catch these first."""
        room_names = self._config.room_names()
        object_names = self._config.object_names()

        if call.tool_name == "goto" and call.arguments.room_name not in room_names:
            raise ValueError("Unknown room.")

        if call.tool_name == "pick":
            if call.arguments.object_name not in object_names:
                raise ValueError("Unknown object.")
            if self._held_object is not None:
                raise ValueError("The robot already holds an object.")

        if call.tool_name == "place":
            if self._held_object != call.arguments.object_name:
                raise ValueError("The robot does not hold that object.")
            place_name = call.arguments.place_name
            if place_name == HUMAN_PLACE_NAME:
                if self._robot_room != self._config.human_room:
                    raise ValueError("The human is not in this room.")
            elif place_name not in room_names or place_name != self._robot_room:
                raise ValueError("Objects can only be placed in the current room or with the human.")

    def _start_step(self) -> None:
        """Clear the last path and fire any failure injectors due at this step."""
        self._last_path = ()
        for injector in self._config.failure_injectors:
            if injector.trigger_step == self._step_number:
                self._fire_injector(injector)

    def _finish_step(
        self,
        tool_name: str,
        status: str,
        message: str,
        observations: list[Observation] | None = None,
        human_reply: str | None = None,
    ) -> ToolResult:
        """Build the result, move the step counter on, and stop at the step limit."""
        result = ToolResult(
            step_number=self._step_number,
            tool_name=tool_name,
            status=status,
            message=message,
            robot_room=self._robot_room,
            held_object=self._held_object,
            observations=observations or [],
            human_reply=human_reply,
        )
        self._step_number += 1
        if self._step_number >= self.MAX_STEPS and not self._terminated:
            self._terminated, self._stop_reason = True, "step_limit"
        return result

    # ------------------------------------------------------------------
    # Failure injection
    # ------------------------------------------------------------------

    def _fire_injector(self, injector) -> None:
        """Apply one scheduled failure and log it."""
        failure_type, target_name = injector.failure_type, injector.target_name
        effect = "applied"

        if failure_type == "object_moved":
            if self._object_places[target_name] in (ROBOT_PLACE_NAME, HUMAN_PLACE_NAME):
                # Do not take an object out of the robot's gripper or the person's hand.
                effect = "skipped_held_or_delivered"
            else:
                self._object_places[target_name] = injector.destination_room
        elif failure_type == "door_blocked":
            self._door_is_open[target_name] = False
        elif failure_type == "failed_pick":
            self._armed_failed_picks[target_name] += 1
        else:  # "false_observation"
            self._armed_false_observations.append((target_name, injector.destination_room))

        self._failure_events.append({
            "step_number": self._step_number,
            "failure_type": failure_type,
            "target_name": target_name,
            "effect": effect,
        })

    def _log_failed_pick_outcome(self, object_name: str, outcome: str) -> None:
        self._failed_pick_outcomes.append({
            "step_number": self._step_number,
            "object_name": object_name,
            "outcome": outcome,
        })

    # ------------------------------------------------------------------
    # Where the robot can walk
    # ------------------------------------------------------------------

    def _walkable_cells(self) -> set[Cell]:
        """Floor cells plus open door cells.

        If a config ever puts two doors on one cell, a closed one still blocks it.
        """
        open_door_cells = set()
        closed_door_cells = set()
        for door in self._config.doors:
            door_cell = (door.cell.column, door.cell.row)
            if self._door_is_open[door.name]:
                open_door_cells.add(door_cell)
            else:
                closed_door_cells.add(door_cell)
        return self._floor_cells | (open_door_cells - closed_door_cells)
