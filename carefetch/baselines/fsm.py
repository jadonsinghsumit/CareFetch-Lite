"""The finite-state machine (FSM) baseline for experiment E1.

It is a hand-written controller with no language model. It plugs into the
agent loop as a ModelAdapter, so it goes through exactly the same validator,
world and traces as the Gemini agent: only the decision-maker changes.

States and what happens in each:

    ASK_WHICH_OBJECT  No known object in the request. Ask the person once.
                      If the answer still names no object, give up with done(false).
    SEARCH            Visit rooms one by one and scan each. Rooms where the
                      object was seen before come first. Two full passes,
                      because scans are noisy.
    PICK              The object was seen here: pick it (up to 3 tries).
    DELIVER           Go to the person's room and hand the object over.
                      Then start SEARCH for the next requested object.
    FINISHED          Call done: success true if everything was delivered.

How it reads the request: it looks for object names and common synonyms
("pills" means medicine, "specs" means glasses), in the order they appear.
It cannot understand anything more subtle; that is the point of the baseline.
"""

import re
from enum import Enum

from carefetch.agent.model_adapter import ModelAdapter, ModelTurn
from carefetch.schemas.common import HUMAN_PLACE_NAME
from carefetch.schemas.world import WorldConfig

# Words the FSM recognises for each object. Object names with underscores
# are also matched with spaces ("water bottle").
OBJECT_SYNONYMS = {
    "medicine": ["medicine", "medicines", "medication", "pills", "tablets"],
    "glasses": ["glasses", "spectacles", "specs", "reading glasses"],
    "phone": ["phone", "mobile", "cellphone", "cell phone", "smartphone"],
    "water_bottle": ["water bottle", "bottle of water", "water", "bottle"],
    "tv_remote": ["tv remote", "remote control", "remote"],
    "keys": ["keys", "key"],
}

MAX_GRASP_ATTEMPTS = 3
MAX_SEARCH_PASSES = 2


class FsmState(Enum):
    ASK_WHICH_OBJECT = "ask_which_object"
    SEARCH = "search"
    PICK = "pick"
    DELIVER = "deliver"
    FINISHED = "finished"


def find_requested_objects(text: str, object_names: set[str]) -> list[str]:
    """Return the known objects mentioned in the text, in the order they appear."""
    lowered_text = text.lower()
    first_position: dict[str, int] = {}
    for object_name in object_names:
        words = OBJECT_SYNONYMS.get(object_name, []) + [object_name, object_name.replace("_", " ")]
        for word in words:
            match = re.search(rf"\b{re.escape(word)}\b", lowered_text)
            if match and (object_name not in first_position or match.start() < first_position[object_name]):
                first_position[object_name] = match.start()
    return sorted(first_position, key=lambda object_name: first_position[object_name])


class FsmController(ModelAdapter):
    """A hand-written controller that behaves like a model adapter."""

    def __init__(self, config: WorldConfig, instruction: str):
        self.model_id = "fsm"
        self._room_names = [room.name for room in config.rooms]
        self._object_names = config.object_names()
        self._human_room = config.human_room
        self._start_room = config.robot_start_room
        self._instruction = instruction
        self.start_episode("", "")

    # ------------------------------------------------------------------
    # ModelAdapter interface
    # ------------------------------------------------------------------

    def start_episode(self, system_instruction: str, first_message: str) -> None:
        # The FSM ignores the prompts; it was given the instruction directly.
        self._robot_room = self._start_room
        self._held_object: str | None = None
        self._last_seen_room: dict[str, str] = {}   # the FSM's own simple memory
        self._rooms_checked_for: dict[str, set[str]] = {}   # rooms where each object was looked for and not seen
        self._targets = find_requested_objects(self._instruction, self._object_names)
        self._delivered: list[str] = []
        self._has_asked = False
        self._last_action: tuple[str, dict] | None = None
        self._done_arguments: dict | None = None
        if self._targets:
            self._begin_search()
        else:
            self._state = FsmState.ASK_WHICH_OBJECT

    def next_turn(self) -> ModelTurn:
        tool_name, arguments = self._choose_action()
        self._last_action = (tool_name, arguments)
        return ModelTurn(tool_name=tool_name, arguments=arguments, model_id=self.model_id,
                         text=f"state={self._state.value}")

    def send_tool_result(self, turn: ModelTurn, result_payload: dict) -> None:
        self._observe(result_payload["result"])

    # ------------------------------------------------------------------
    # Choosing the next action in each state
    # ------------------------------------------------------------------

    @property
    def _current_target(self) -> str:
        return self._targets[0]

    def _choose_action(self) -> tuple[str, dict]:
        if self._state == FsmState.FINISHED:
            return "done", self._done_arguments

        if self._state == FsmState.ASK_WHICH_OBJECT:
            if self._has_asked:
                return self._finish(False, "I could not tell which object you need.")
            return "ask_human", {"question": "Which object would you like me to bring?"}

        if self._state == FsmState.PICK:
            return "pick", {"object_name": self._current_target}

        if self._state == FsmState.DELIVER:
            if self._robot_room != self._human_room:
                return "goto", {"room_name": self._human_room}
            return "place", {"object_name": self._current_target, "place_name": HUMAN_PLACE_NAME}

        # SEARCH
        target = self._current_target
        if self._last_seen_room.get(target) == self._robot_room:
            self._state = FsmState.PICK
            return "pick", {"object_name": target}
        if self._robot_room in self._rooms_to_search and not self._scanned_current_room:
            return "scan_room", {}
        if self._robot_room in self._rooms_to_search:
            self._rooms_to_search.remove(self._robot_room)
        if not self._rooms_to_search:
            self._search_passes += 1
            if self._search_passes >= MAX_SEARCH_PASSES:
                return self._finish(False, f"I searched every room I could reach but did not find {target}.")
            self._rooms_to_search = [room for room in self._room_names if room not in self._unreachable_rooms]
            self._scanned_current_room = False
            if self._robot_room in self._rooms_to_search:
                return "scan_room", {}
        return "goto", {"room_name": self._rooms_to_search[0]}

    def _finish(self, success: bool, summary: str) -> tuple[str, dict]:
        self._state = FsmState.FINISHED
        self._done_arguments = {"success": success, "summary": summary}
        return "done", self._done_arguments

    def _begin_search(self) -> None:
        """Start looking for the current target.

        Order: the room it was last seen in, then rooms not yet checked for it
        (starting here), then rooms already checked (scans are noisy, so they
        are worth a second look, but last).
        """
        self._state = FsmState.SEARCH
        self._search_passes = 0
        self._grasp_attempts = 0
        self._unreachable_rooms: set[str] = set()
        self._scanned_current_room = False
        target = self._current_target
        remembered_room = self._last_seen_room.get(target)
        checked_rooms = self._rooms_checked_for.get(target, set())
        unchecked_rooms = [room for room in [self._robot_room] + self._room_names if room not in checked_rooms]
        already_checked_rooms = [room for room in self._room_names if room in checked_rooms]
        search_order = [remembered_room] + unchecked_rooms + already_checked_rooms
        self._rooms_to_search = []
        for room_name in search_order:
            if room_name and room_name not in self._rooms_to_search:
                self._rooms_to_search.append(room_name)

    # ------------------------------------------------------------------
    # Reading each result and moving between states
    # ------------------------------------------------------------------

    def _observe(self, result: dict) -> None:
        self._robot_room = result["robot_room"]
        self._held_object = result.get("held_object")
        if self._last_action is None or result["status"] == "rejected":
            return
        tool_name, arguments = self._last_action

        if tool_name == "goto":
            if result["status"] == "success":
                self._scanned_current_room = False
            else:
                # Blocked: do not try this room again for this object.
                self._unreachable_rooms.add(arguments["room_name"])
                if arguments["room_name"] in self._rooms_to_search:
                    self._rooms_to_search.remove(arguments["room_name"])
                if self._state == FsmState.DELIVER:
                    self._finish(False, "The way to the person is blocked.")

        elif tool_name == "scan_room":
            self._scanned_current_room = True
            for observation in result.get("observations", []):
                object_name, room_name = observation["object_name"], observation["room_name"]
                if observation["detected"]:
                    self._last_seen_room[object_name] = room_name
                    self._rooms_checked_for.get(object_name, set()).discard(room_name)
                else:
                    self._rooms_checked_for.setdefault(object_name, set()).add(room_name)
                    if self._last_seen_room.get(object_name) == room_name:
                        del self._last_seen_room[object_name]

        elif tool_name == "pick":
            self._observe_pick(result)

        elif tool_name == "place" and result["status"] == "success":
            self._delivered.append(self._targets.pop(0))
            if self._targets:
                self._begin_search()
            else:
                delivered_text = ", ".join(self._delivered)
                self._finish(True, f"Delivered: {delivered_text}.")

        elif tool_name == "ask_human":
            self._has_asked = True
            reply_text = result.get("human_reply") or ""
            self._targets = find_requested_objects(reply_text, self._object_names)
            if self._targets:
                self._begin_search()
            else:
                self._finish(False, "I could not tell which object you need.")

    def _observe_pick(self, result: dict) -> None:
        target = self._current_target
        if result["status"] == "success":
            self._state = FsmState.DELIVER
            self._grasp_attempts = 0
            return
        object_is_absent = any(
            observation["object_name"] == target and not observation["detected"]
            for observation in result.get("observations", [])
        )
        self._grasp_attempts += 1
        if object_is_absent or self._grasp_attempts >= MAX_GRASP_ATTEMPTS:
            # Wrong room, or it will not come loose: forget it here and keep searching.
            self._last_seen_room.pop(target, None)
            self._grasp_attempts = 0
            self._state = FsmState.SEARCH
            self._scanned_current_room = True
        else:
            self._state = FsmState.PICK
