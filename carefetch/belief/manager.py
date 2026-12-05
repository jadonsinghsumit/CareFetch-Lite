"""The belief manager: the agent's memory of where objects are, in three variants.

    B1  no memory     : keeps nothing. The agent only has the latest tool results.
    B2  basic memory  : remembers the last place each object was seen or put,
                        always with confidence 1.0, and never doubts it.
    B3  uncertainty-aware : keeps a probability for every room, updated with
                        Bayes' rule (fuse), decayed with age, checked for
                        contradictions, and predicts each action's outcome and
                        verifies it afterwards. A failed check marks the belief
                        "contradicted", which tells the agent to look again.

The agent and its prompt are the same for all three; only memory_text() differs.
That is what experiment E2 compares.

The manager only learns from tool results, never from the world's hidden state.
"""

from dataclasses import dataclass

from carefetch.belief.update_rules import (
    RoomProbabilities,
    decay_toward_uniform,
    fuse_scan_observation,
    is_contradicted,
    most_likely_room,
    object_is_certainly_absent,
    object_is_certainly_here,
    uniform_probabilities,
)
from carefetch.schemas.belief import BeliefEntry, BeliefState, BeliefVariant
from carefetch.schemas.common import HUMAN_PLACE_NAME, ROBOT_PLACE_NAME
from carefetch.schemas.tools import ToolCall, ToolResult
from carefetch.schemas.world import WorldConfig
from carefetch.world.apartment import PublicState


@dataclass(frozen=True)
class BeliefSettings:
    """Tuning values for B3. Chosen so B3 behaves visibly differently from B2."""

    decay_rate: float = 0.05            # per step; a sure belief falls to about 0.78 after 5 steps
    confidence_threshold: float = 0.5   # below this, B3 says "unknown" instead of naming a room
    stale_after_steps: int = 8          # an entry not confirmed for this many steps is "stale"
    ruled_out_below: float = 0.05       # rooms below this are listed as "ruled out"


class BeliefManager:
    """Memory for one episode. Create a new one for every episode."""

    def __init__(self, variant: BeliefVariant, config: WorldConfig, settings: BeliefSettings | None = None):
        self.variant = variant
        self._settings = settings or BeliefSettings()
        self._room_names = [room.name for room in config.rooms]
        self._object_names = {world_object.name for world_object in config.objects}
        # Sensor rates are known to the robot (they are in the prompt too).
        self._detection_probability = config.perception.detection_probability
        self._false_positive_probability = config.perception.false_positive_probability
        self._current_step = 0

        # Shared by B2 and B3: objects whose place is certain ("robot" or "human").
        self._certain_place: dict[str, str] = {}
        # B2 only: the last room each object was seen in.
        self._last_seen_room: dict[str, str] = {}
        # B3 only: a probability per room, for objects not held or delivered.
        self._room_probabilities: dict[str, RoomProbabilities] = {}

        # Bookkeeping for the schema fields.
        self._last_seen_step: dict[str, int] = {}
        self._source: dict[str, str] = {}
        self._contradicted: set[str] = set()
        self._expected_place: dict[str, str] = {}
        self._verified: dict[str, bool] = {}
        self._failed_checks: list[str] = []      # plain-English notes for this step

    # ------------------------------------------------------------------
    # BeliefTracker interface (used by the agent loop)
    # ------------------------------------------------------------------

    def before_action(self, tool_call: ToolCall, public_state: PublicState) -> None:
        """B3 writes down what it expects the action to do (predict)."""
        if self.variant != "B3":
            return
        if tool_call.tool_name == "pick":
            self._predict(tool_call.arguments.object_name, ROBOT_PLACE_NAME)
        elif tool_call.tool_name == "place":
            self._predict(tool_call.arguments.object_name, tool_call.arguments.place_name)
        elif tool_call.tool_name == "scan_room":
            # Expect to see every object we are fairly sure is in this room.
            for object_name, probabilities in self._room_probabilities.items():
                believed_room, confidence = most_likely_room(probabilities)
                if believed_room == public_state.robot_room and confidence >= self._settings.confidence_threshold:
                    self._predict(object_name, believed_room)

    def after_action(self, tool_call: ToolCall | None, result: ToolResult) -> None:
        """Update the memory from one tool result (called for rejected steps too)."""
        self._current_step = result.step_number + 1
        self._failed_checks = []
        if self.variant == "B1":
            return
        if self.variant == "B3":
            self._age_all_beliefs(steps_elapsed=1)
        if tool_call is None or result.status == "rejected":
            return

        if tool_call.tool_name == "scan_room":
            self._learn_from_scan(result)
        elif tool_call.tool_name == "pick":
            self._learn_from_pick(tool_call.arguments.object_name, result)
        elif tool_call.tool_name == "place" and result.status == "success":
            self._learn_from_place(tool_call.arguments.object_name, tool_call.arguments.place_name, result)

    def memory_text(self) -> str:
        if self.variant == "B1":
            return "No memory is kept (B1). Rely on the latest tool results."
        if self.variant == "B2":
            return self._b2_memory_text()
        return self._b3_memory_text()

    # ------------------------------------------------------------------
    # The schema view (for traces, the demo and tests)
    # ------------------------------------------------------------------

    def state(self) -> BeliefState:
        """The memory as a schema-checked BeliefState."""
        entries = {}
        if self.variant != "B1":
            for object_name in sorted(self._tracked_objects()):
                entries[object_name] = self._entry_for(object_name)
        return BeliefState(variant=self.variant, current_step=self._current_step, entries=entries)

    def room_probabilities(self, object_name: str) -> RoomProbabilities:
        """B3's full distribution for one object (empty if held, delivered or never seen)."""
        return dict(self._room_probabilities.get(object_name, {}))

    # ------------------------------------------------------------------
    # Learning from each kind of result
    # ------------------------------------------------------------------

    def _learn_from_scan(self, result: ToolResult) -> None:
        scanned_room = result.robot_room
        for observation in result.observations:
            object_name = observation.object_name
            if object_name in self._certain_place:
                continue   # we are holding it or delivered it; a scan says nothing new

            if self.variant == "B2":
                # B2 only remembers sightings and ignores misses.
                if observation.detected:
                    self._last_seen_room[object_name] = scanned_room
                    self._mark_seen(object_name, "scan")
                continue

            # B3: Bayes update, then contradiction and verification checks.
            before = self._probabilities_for(object_name)
            believed_room_before, confidence_before = most_likely_room(before)
            after = fuse_scan_observation(
                before, scanned_room, observation.detected,
                self._detection_probability, self._false_positive_probability)
            self._room_probabilities[object_name] = after
            if observation.detected:
                self._mark_seen(object_name, "scan")
            elif object_name not in self._source:
                self._source[object_name] = "scan"

            self._verify(object_name, actual_place=scanned_room if observation.detected else None,
                         description=f"the scan of {scanned_room} did not see it")
            if is_contradicted(believed_room_before, confidence_before, after, self._settings.confidence_threshold):
                if scanned_room == believed_room_before:
                    what_happened = "the scan there did not see it"
                else:
                    what_happened = f"the scan of {scanned_room} saw it there instead"
                self._mark_contradicted(
                    object_name, f"{object_name} was believed to be in {believed_room_before}, but {what_happened}")
            elif observation.detected and most_likely_room(after)[0] == scanned_room:
                self._contradicted.discard(object_name)   # confirmed again

    def _learn_from_pick(self, object_name: str, result: ToolResult) -> None:
        robot_room = result.robot_room
        if result.status == "success":
            self._certain_place[object_name] = ROBOT_PLACE_NAME
            self._room_probabilities.pop(object_name, None)
            self._last_seen_room.pop(object_name, None)
            self._mark_seen(object_name, "action_result")
            self._contradicted.discard(object_name)
            self._verify(object_name, actual_place=ROBOT_PLACE_NAME, description="")
            return

        object_is_absent = any(
            observation.object_name == object_name and not observation.detected
            for observation in result.observations
        )
        if self.variant == "B2":
            if not object_is_absent:
                # A failed grasp means it was right here.
                self._last_seen_room[object_name] = robot_room
                self._mark_seen(object_name, "action_result")
            return   # B2 never doubts its memory, so "not here" is ignored

        # B3
        before = self._probabilities_for(object_name)
        believed_room_before, confidence_before = most_likely_room(before)
        if object_is_absent:
            after = object_is_certainly_absent(before, robot_room)
            self._room_probabilities[object_name] = after
            self._source.setdefault(object_name, "action_result")
            self._verify(object_name, actual_place=None, description=f"pick found it is not in {robot_room}")
            if is_contradicted(believed_room_before, confidence_before, after, self._settings.confidence_threshold):
                self._mark_contradicted(object_name, f"{object_name} is not in {robot_room} after all")
        else:
            # Grasp failed: the object is certainly here, the pick just did not work.
            self._room_probabilities[object_name] = object_is_certainly_here(before, robot_room)
            self._mark_seen(object_name, "action_result")
            self._contradicted.discard(object_name)
            self._verify(object_name, actual_place=robot_room, description="the grasp failed; it is still here")

    def _learn_from_place(self, object_name: str, place_name: str, result: ToolResult) -> None:
        self._mark_seen(object_name, "action_result")
        self._contradicted.discard(object_name)
        if self.variant == "B3":
            self._verify(object_name, actual_place=place_name, description="")
        if place_name == HUMAN_PLACE_NAME:
            self._certain_place[object_name] = HUMAN_PLACE_NAME
            return
        # Put down in a room: we know exactly where it is again.
        self._certain_place.pop(object_name, None)
        if self.variant == "B2":
            self._last_seen_room[object_name] = place_name
        else:
            self._room_probabilities[object_name] = object_is_certainly_here(
                uniform_probabilities(self._room_names), place_name)

    # ------------------------------------------------------------------
    # Small helpers
    # ------------------------------------------------------------------

    def _probabilities_for(self, object_name: str) -> RoomProbabilities:
        """B3's current distribution for an object, starting from "could be anywhere"."""
        if object_name not in self._room_probabilities:
            self._room_probabilities[object_name] = uniform_probabilities(self._room_names)
        return self._room_probabilities[object_name]

    def _age_all_beliefs(self, steps_elapsed: int) -> None:
        for object_name, probabilities in self._room_probabilities.items():
            self._room_probabilities[object_name] = decay_toward_uniform(
                probabilities, steps_elapsed, self._settings.decay_rate)

    def _mark_seen(self, object_name: str, source: str) -> None:
        # result.step_number is current_step - 1: the step that just happened.
        self._last_seen_step[object_name] = self._current_step - 1
        self._source[object_name] = source

    def _mark_contradicted(self, object_name: str, note: str) -> None:
        self._contradicted.add(object_name)
        # One warning per object per step is enough; a failed prediction may already have said it.
        already_warned = any(existing.split(" ")[:3] == ["expected", object_name, "at"] for existing in self._failed_checks)
        if not already_warned:
            self._failed_checks.append(note)

    def _predict(self, object_name: str, expected_place: str) -> None:
        self._expected_place[object_name] = expected_place
        self._verified.pop(object_name, None)

    def _verify(self, object_name: str, actual_place: str | None, description: str) -> None:
        """Compare an outstanding prediction with what actually happened."""
        if object_name not in self._expected_place or object_name in self._verified:
            return
        matches = actual_place == self._expected_place[object_name]
        self._verified[object_name] = matches
        if not matches and description:
            self._failed_checks.append(
                f"expected {object_name} at {self._expected_place[object_name]}, but {description}")

    def _tracked_objects(self) -> set[str]:
        return set(self._certain_place) | set(self._last_seen_room) | set(self._room_probabilities)

    def _age_of(self, object_name: str) -> int | None:
        last_seen = self._last_seen_step.get(object_name)
        return None if last_seen is None else self._current_step - 1 - last_seen

    def _validity_for(self, object_name: str) -> str:
        if self.variant == "B2" or object_name in self._certain_place:
            return "valid"
        if object_name in self._contradicted:
            return "contradicted"
        age = self._age_of(object_name)
        if age is not None and age >= self._settings.stale_after_steps:
            return "stale"
        return "valid"

    def _believed_place(self, object_name: str) -> tuple[str | None, float]:
        if object_name in self._certain_place:
            return self._certain_place[object_name], 1.0
        if self.variant == "B2":
            return self._last_seen_room.get(object_name), (1.0 if object_name in self._last_seen_room else 0.0)
        believed_room, confidence = most_likely_room(self._room_probabilities.get(object_name, {}))
        if believed_room is None or confidence < self._settings.confidence_threshold:
            return None, 0.0
        return believed_room, confidence

    def _entry_for(self, object_name: str) -> BeliefEntry:
        believed_place, confidence = self._believed_place(object_name)
        expected_place = self._expected_place.get(object_name)
        return BeliefEntry(
            object_name=object_name,
            believed_place=believed_place,
            confidence=round(confidence, 4),
            last_seen_step=self._last_seen_step.get(object_name),
            source=self._source.get(object_name, "scan"),
            validity=self._validity_for(object_name),
            expected_place=expected_place,
            verified=self._verified.get(object_name) if expected_place else None,
        )

    # ------------------------------------------------------------------
    # Memory text shown to the model
    # ------------------------------------------------------------------

    def _describe_certain_place(self, place: str) -> str:
        return "held by the robot" if place == ROBOT_PLACE_NAME else "delivered to the person"

    def _b2_memory_text(self) -> str:
        lines = []
        for object_name in sorted(self._tracked_objects()):
            if object_name in self._certain_place:
                lines.append(f"- {object_name}: {self._describe_certain_place(self._certain_place[object_name])}")
            else:
                lines.append(f"- {object_name}: {self._last_seen_room[object_name]} "
                             f"(last seen at step {self._last_seen_step[object_name]})")
        if not lines:
            return "Remembered places (B2): nothing remembered yet."
        return "Remembered places (B2, last place each object was seen):\n" + "\n".join(lines)

    def _b3_memory_text(self) -> str:
        lines = []
        for object_name in sorted(self._tracked_objects()):
            if object_name in self._certain_place:
                lines.append(f"- {object_name}: {self._describe_certain_place(self._certain_place[object_name])}")
                continue
            believed_place, confidence = self._believed_place(object_name)
            validity = self._validity_for(object_name)
            probabilities = self._room_probabilities[object_name]
            ruled_out = [room for room in self._room_names if probabilities[room] < self._settings.ruled_out_below]
            ruled_out_text = f"; ruled out: {', '.join(ruled_out)}" if ruled_out else ""
            if believed_place is None:
                lines.append(f"- {object_name}: unknown{ruled_out_text}" + (f" ({validity})" if validity != "valid" else ""))
            else:
                last_seen = self._last_seen_step.get(object_name)
                seen_text = f", last seen at step {last_seen}" if last_seen is not None else ""
                lines.append(f"- {object_name}: {believed_place} (confidence {confidence:.2f}{seen_text}, {validity})")
        if not lines:
            text = "Beliefs (B3): nothing observed yet."
        else:
            text = "Beliefs (B3, confidence = probability the object is there):\n" + "\n".join(lines)
        if self._failed_checks:
            text += "\nCheck again before relying on memory: " + "; ".join(self._failed_checks) + "."
        return text
