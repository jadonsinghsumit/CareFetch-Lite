"""The command validator: the safety layer between the agent and the world.

Every tool call the agent (or the FSM) wants to make goes through here first.
A call reaches the world only if it passes all three checks:

    1. Whitelist     - the tool name is one of the six contracted tools.
    2. Schema        - the arguments have the right names and types.
    3. Preconditions - the call makes sense right now (for example, you can
                       only place an object you are holding).

The validator only uses what the robot can know: the static names of rooms
and objects, and the world's public state (robot room, held object). It never
looks at where objects really are, so it cannot leak hidden information.
"""

from dataclasses import dataclass

from pydantic import ValidationError

from carefetch.schemas.common import HUMAN_PLACE_NAME
from carefetch.schemas.tools import ALLOWED_TOOL_NAMES, TOOL_CALL_ADAPTER, ToolCall
from carefetch.schemas.world import WorldConfig
from carefetch.world.apartment import PublicState

# Name used in the trace when the model replied without any tool call.
NO_TOOL_CALL_NAME = "no_tool_call"


@dataclass(frozen=True)
class ValidationDecision:
    """The validator's answer for one proposed call."""

    accepted: bool
    tool_call: ToolCall | None   # The checked call, only when accepted.
    message: str                 # Why it was rejected, in plain English for the agent.


class ToolCallValidator:
    """Check proposed tool calls before they reach the world."""

    def __init__(self, config: WorldConfig):
        # Static facts the robot is allowed to know.
        self._room_names = config.room_names()
        self._object_names = config.object_names()
        self._human_room = config.human_room

    def check(self, tool_name: str | None, arguments: dict | None, public_state: PublicState) -> ValidationDecision:
        """Return an accepted ToolCall, or a rejection with a helpful message."""
        # 1. Whitelist.
        if not tool_name:
            return self._reject("No tool call was made. Reply with exactly one tool call.")
        if tool_name not in ALLOWED_TOOL_NAMES:
            allowed_list = ", ".join(ALLOWED_TOOL_NAMES)
            return self._reject(f"Unknown tool '{tool_name}'. Use one of: {allowed_list}.")

        # 2. Schema.
        if arguments is None:
            arguments = {}
        if not isinstance(arguments, dict):
            return self._reject(f"Arguments for {tool_name} must be an object with named fields.")
        try:
            tool_call = TOOL_CALL_ADAPTER.validate_python({"tool_name": tool_name, "arguments": arguments})
        except ValidationError as error:
            return self._reject(f"Invalid arguments for {tool_name}: {self._describe_schema_errors(error)}")

        # 3. Preconditions.
        problem = self._find_precondition_problem(tool_call, public_state)
        if problem:
            return self._reject(problem)
        return ValidationDecision(accepted=True, tool_call=tool_call, message="Accepted.")

    # ------------------------------------------------------------------

    def _find_precondition_problem(self, tool_call: ToolCall, public_state: PublicState) -> str | None:
        """Return a plain-English problem, or None if the call is fine right now."""
        arguments = tool_call.arguments

        if tool_call.tool_name == "goto" and arguments.room_name not in self._room_names:
            return f"There is no room called '{arguments.room_name}'. Rooms: {self._sorted_list(self._room_names)}."

        if tool_call.tool_name == "pick":
            if arguments.object_name not in self._object_names:
                return (
                    f"There is no object called '{arguments.object_name}' in this home. "
                    f"Objects: {self._sorted_list(self._object_names)}."
                )
            if public_state.held_object is not None:
                return f"You are already holding {public_state.held_object}. Place it before picking another object."

        if tool_call.tool_name == "place":
            if public_state.held_object != arguments.object_name:
                holding_text = public_state.held_object or "nothing"
                return f"You cannot place {arguments.object_name}: you are holding {holding_text}."
            if arguments.place_name == HUMAN_PLACE_NAME:
                if public_state.robot_room != self._human_room:
                    return f"The person is in {self._human_room}. Go there before placing with 'human'."
            elif arguments.place_name != public_state.robot_room:
                return (
                    f"You can only place an object in the room you are in ({public_state.robot_room}) "
                    f"or with 'human'."
                )

        return None

    @staticmethod
    def _reject(message: str) -> ValidationDecision:
        return ValidationDecision(accepted=False, tool_call=None, message=message)

    @staticmethod
    def _sorted_list(names: set[str]) -> str:
        return ", ".join(sorted(names))

    @staticmethod
    def _describe_schema_errors(error: ValidationError) -> str:
        """Turn pydantic's error list into one short sentence the model can act on."""
        problems = []
        for error_details in error.errors():
            # Drop the internal path parts ("goto", "arguments") and keep the field name.
            field_path = [str(part) for part in error_details["loc"] if part not in ("arguments",)]
            field_name = field_path[-1] if field_path else "arguments"
            problems.append(f"{field_name}: {error_details['msg']}")
        return "; ".join(problems)
