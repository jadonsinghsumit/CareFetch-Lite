"""Apartment state and tool execution. Run samples with python -m carefetch.world.sample."""

from collections import Counter
from collections.abc import Callable
from dataclasses import dataclass

import numpy as np

from carefetch.schemas.tools import TOOL_CALL_ADAPTER, Observation, ToolCall, ToolResult
from carefetch.schemas.world import WorldConfig
from carefetch.world.navigation import Cell, astar


@dataclass(frozen=True)
class PublicState:
    """State the Step 3 validator may read without learning object locations."""

    robot_room: str
    held_object: str | None
    step_number: int
    terminated: bool


class ApartmentWorld:
    """Execute schema-valid calls after Step 3's validator checks preconditions.

    Invalid preconditions raise ValueError without advancing time. The validator
    should instead return a rejection via record_rejection(). See docs/world.md.
    """

    MAX_STEPS = 25

    # --- Setup and episode reset ---

    def __init__(self, config: WorldConfig, human_reply: Callable[[str], str] | None = None):
        self._config = WorldConfig.model_validate_json(config.model_dump_json())
        self._human_reply = human_reply or (lambda question: "I don't know.")
        self._floor = {
            (cell.column, cell.row)
            for room in self._config.rooms
            for cell in room.floor_cells()
        }
        self.reset()

    def reset(self) -> PublicState:
        """Restore initial state and the seeded random stream."""
        # WorldConfig accepts signed seeds; map negatives into NumPy's seed range.
        self._rng = np.random.default_rng(self._config.seed % (2**64))
        self._robot_room = self._config.robot_start_room
        start_cell = self._config.room_by_name(self._robot_room).top_left
        self._robot_cell = (start_cell.column, start_cell.row)
        self._held_object: str | None = None
        self._places = {obj.name: obj.start_room for obj in self._config.objects}
        self._doors = {door.name: door.is_open for door in self._config.doors}
        self._step = 0
        self._terminated = False
        self._stop_reason: str | None = None
        self._failed_picks: Counter[str] = Counter()
        self._false_observations: list[tuple[str, str]] = []
        self._events: list[dict] = []
        self._last_path: tuple[Cell, ...] = ()
        return self.public_state

    # --- Public state and developer diagnostics ---

    @property
    def public_state(self) -> PublicState:
        return PublicState(self._robot_room, self._held_object, self._step, self._terminated)

    def debug_snapshot(self) -> dict:
        """Ground truth for tests/evaluation/UI only. Never put this in an agent prompt."""
        return {
            "robot_room": self._robot_room,
            "robot_cell": self._robot_cell,
            "held_object": self._held_object,
            "object_places": dict(self._places),
            "door_states": dict(self._doors),
            "step_number": self._step,
            "terminated": self._terminated,
            "stop_reason": self._stop_reason,
            "last_path": self._last_path,
            "failure_events": [dict(event) for event in self._events],
            "pending_failed_picks": dict(self._failed_picks),
            "pending_false_observations": list(self._false_observations),
        }

    # --- Execute one action or record a validator rejection ---

    def step(self, call: ToolCall) -> ToolResult:
        """Execute one validated tool call; result numbering starts at zero."""
        self._check_active()
        # Also protects scripted callers from malformed/constructed model instances.
        call = TOOL_CALL_ADAPTER.validate_python(call.model_dump())
        self._check_preconditions(call)
        self._begin_step()
        name = call.tool_name
        args = call.arguments
        status = "success"
        observations = []
        reply = None
        if name == "goto":
            destination = args.room_name
            destination_cell = self._config.room_by_name(destination).top_left
            goal = (destination_cell.column, destination_cell.row)
            path = astar(self._robot_cell, goal, self._walkable())
            if path is None:
                status, message = "failure", f"No open path to {destination}."
            else:
                self._last_path = path
                self._robot_cell, self._robot_room = path[-1], destination
                message = f"Arrived in {destination}."
        elif name == "scan_room":
            observations = self._scan()
            seen = [obs.object_name for obs in observations if obs.detected]
            message = "You see: " + (", ".join(seen) if seen else "nothing") + "."
        elif name == "pick":
            object_name = args.object_name
            forced = self._failed_picks[object_name] > 0
            if forced:
                self._failed_picks[object_name] -= 1
                if not self._failed_picks[object_name]:
                    del self._failed_picks[object_name]
            if self._places[object_name] != self._robot_room:
                status, message = "failure", f"{object_name} is not in this room."
                observations = [
                    Observation(
                        object_name=object_name,
                        room_name=self._robot_room,
                        detected=False,
                    )
                ]
            elif forced or self._rng.random() >= self._config.manipulation.grasp_success_probability:
                status, message = "failure", f"Could not grasp {object_name}."
            else:
                self._held_object = object_name
                self._places[object_name] = "robot"
                message = f"Picked up {object_name}."
        elif name == "place":
            self._places[args.object_name] = args.place_name
            self._held_object = None
            message = f"Placed {args.object_name} at {args.place_name}."
        elif name == "ask_human":
            reply = str(self._human_reply(args.question))
            message = "The person replied."
        else:  # done: this records a claim, not a ground-truth success score.
            self._terminated, self._stop_reason = True, "done"
            message = args.summary
        return self._finish_step(name, status, message, observations, reply)

    def record_rejection(self, tool_name: str, message: str) -> ToolResult:
        """Count a validator-rejected call without executing that command."""
        self._check_active()
        self._begin_step()
        return self._finish_step(tool_name, "rejected", message, [], None)

    # --- Preconditions and step accounting ---

    def _check_active(self) -> None:
        if self._terminated:
            raise RuntimeError("Episode ended; call reset() before another action.")

    def _check_preconditions(self, call: ToolCall) -> None:
        name = call.tool_name
        args = call.arguments
        rooms, objects = self._config.room_names(), self._config.object_names()
        if name == "goto" and args.room_name not in rooms:
            raise ValueError("Unknown room.")
        if name == "pick":
            if args.object_name not in objects:
                raise ValueError("Unknown object.")
            if self._held_object is not None:
                raise ValueError("The robot already holds an object.")
        if name == "place":
            if self._held_object != args.object_name:
                raise ValueError("The robot does not hold that object.")
            if args.place_name == "human":
                if self._robot_room != self._config.human_room:
                    raise ValueError("The human is not in this room.")
            elif args.place_name not in rooms or args.place_name != self._robot_room:
                raise ValueError("Objects can only be placed in the current room or with the human.")

    def _finish_step(
        self,
        name: str,
        status: str,
        message: str,
        observations: list[Observation],
        reply: str | None,
    ) -> ToolResult:
        result = ToolResult(
            step_number=self._step,
            tool_name=name,
            status=status,
            message=message,
            robot_room=self._robot_room,
            held_object=self._held_object,
            observations=observations,
            human_reply=reply,
        )
        self._step += 1
        if self._step >= self.MAX_STEPS and not self._terminated:
            self._terminated, self._stop_reason = True, "step_limit"
        return result

    # --- Scheduled failures ---

    def _begin_step(self) -> None:
        self._last_path = ()
        for injector in self._config.failure_injectors:
            if injector.trigger_step != self._step:
                continue
            kind, target = injector.failure_type, injector.target_name
            effect = "applied"
            if kind == "object_moved":
                if self._places[target] in ("robot", "human"):
                    effect = "skipped_held_or_delivered"
                else:
                    self._places[target] = injector.destination_room
            elif kind == "door_blocked":
                self._doors[target] = False
            elif kind == "failed_pick":
                self._failed_picks[target] += 1
            else:
                self._false_observations.append((target, injector.destination_room))
            self._events.append({
                "step_number": self._step,
                "failure_type": kind,
                "target_name": target,
                "effect": effect,
            })

    # --- Noisy perception and navigable cells ---

    def _scan(self) -> list[Observation]:
        observations = []
        for obj in self._config.objects:
            present = self._places[obj.name] == self._robot_room
            if present:
                probability = self._config.perception.detection_probability
            else:
                probability = self._config.perception.false_positive_probability
            detected = bool(self._rng.random() < probability)
            forced = (obj.name, self._robot_room)
            if forced in self._false_observations:
                self._false_observations.remove(forced)
                detected = True
            observations.append(Observation(
                object_name=obj.name,
                room_name=self._robot_room,
                detected=detected,
            ))
        return observations

    def _walkable(self) -> set[Cell]:
        # If a config puts two doors at one cell, a closed one still blocks it.
        open_cells = set()
        closed_cells = set()
        for door in self._config.doors:
            cell = (door.cell.column, door.cell.row)
            if self._doors[door.name]:
                open_cells.add(cell)
            else:
                closed_cells.add(cell)
        return self._floor | (open_cells - closed_cells)
