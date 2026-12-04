"""Schemas for the six tools the agent can call, and for what each call returns.

How a tool call flows:
    agent  --ToolCall-->  validator  --ToolCall-->  world  --ToolResult-->  agent

Each tool has two models:
    * an "arguments" model: the inputs, which Gemini fills in;
    * a "call" model: the tool name plus its arguments.

ToolCall is the union of all six call models. Pydantic picks the right one
from the "tool_name" field, so invalid tool names are rejected straight away.
The validator still has to check the preconditions (for example, "you must
hold an object before you can place it"). Those checks need the world state,
so they are not part of the schema.
"""

from typing import Annotated, Literal, Union

from pydantic import BaseModel, ConfigDict, Field, TypeAdapter

from carefetch.schemas.common import EntityName, StepNumber


class StrictModel(BaseModel):
    """Base model that rejects any field it does not know about.

    If Gemini invents an extra argument, we want an error, not silence.
    """

    model_config = ConfigDict(extra="forbid")


# ---------------------------------------------------------------------------
# Tool arguments: what goes inside each call
# ---------------------------------------------------------------------------


class GotoArguments(StrictModel):
    """Move the robot to a room. The world plans the path with A*."""

    room_name: EntityName = Field(description="The room to move to, e.g. 'kitchen'.")


class ScanRoomArguments(StrictModel):
    """Look for objects in the room the robot is in now. Takes no inputs.

    The scan is noisy: it can miss an object that is there, or report
    one that is not.
    """


class PickArguments(StrictModel):
    """Pick up an object in the current room. The grasp can fail."""

    object_name: EntityName = Field(description="The object to pick up, e.g. 'glasses'.")


class PlaceArguments(StrictModel):
    """Put down the object the robot is holding.

    Use place_name "human" to hand the object to the person.
    """

    object_name: EntityName = Field(description="The object the robot is holding.")
    place_name: EntityName = Field(
        description="A room name, or 'human' to hand the object to the person."
    )


class AskHumanArguments(StrictModel):
    """Ask the person a question, for example when an instruction is unclear."""

    question: str = Field(min_length=1, max_length=300, description="The question to ask.")


class DoneArguments(StrictModel):
    """End the episode and report the outcome."""

    success: bool = Field(description="True if the task was completed.")
    summary: str = Field(
        min_length=1,
        max_length=300,
        description="One or two sentences on what happened, or why the task was refused.",
    )


# ---------------------------------------------------------------------------
# Tool calls: the tool name plus its arguments
# ---------------------------------------------------------------------------


class GotoCall(StrictModel):
    tool_name: Literal["goto"] = "goto"
    arguments: GotoArguments


class ScanRoomCall(StrictModel):
    tool_name: Literal["scan_room"] = "scan_room"
    arguments: ScanRoomArguments = Field(default_factory=ScanRoomArguments)


class PickCall(StrictModel):
    tool_name: Literal["pick"] = "pick"
    arguments: PickArguments


class PlaceCall(StrictModel):
    tool_name: Literal["place"] = "place"
    arguments: PlaceArguments


class AskHumanCall(StrictModel):
    tool_name: Literal["ask_human"] = "ask_human"
    arguments: AskHumanArguments


class DoneCall(StrictModel):
    tool_name: Literal["done"] = "done"
    arguments: DoneArguments


# One type that can hold any of the six calls. The "tool_name" field
# decides which model is used.
ToolCall = Annotated[
    Union[GotoCall, ScanRoomCall, PickCall, PlaceCall, AskHumanCall, DoneCall],
    Field(discriminator="tool_name"),
]

# Use this to turn a plain dict (for example, from Gemini) into a ToolCall:
#     tool_call = TOOL_CALL_ADAPTER.validate_python({"tool_name": "goto", ...})
TOOL_CALL_ADAPTER: TypeAdapter = TypeAdapter(ToolCall)

# The only tool names the agent may use, mapped to their arguments model.
# The validator uses this as its whitelist. Step 3 uses it to build the
# Gemini function declarations.
TOOL_ARGUMENTS_BY_NAME: dict[str, type[StrictModel]] = {
    "goto": GotoArguments,
    "scan_room": ScanRoomArguments,
    "pick": PickArguments,
    "place": PlaceArguments,
    "ask_human": AskHumanArguments,
    "done": DoneArguments,
}

ALLOWED_TOOL_NAMES: tuple[str, ...] = tuple(TOOL_ARGUMENTS_BY_NAME)


# ---------------------------------------------------------------------------
# Tool results: what the world (or the validator) sends back
# ---------------------------------------------------------------------------


class Observation(StrictModel):
    """One thing the robot noticed during a scan or an action.

    Observations can be wrong on purpose (false observations), so the
    belief manager should not trust them blindly.
    """

    object_name: EntityName
    room_name: EntityName
    detected: bool = Field(
        description="True if the object was seen in the room, False if the robot looked and did not see it."
    )


class ToolResult(StrictModel):
    """The answer to one tool call.

    status meanings:
        "success"  the action worked;
        "failure"  the world tried and it did not work (blocked door, failed grasp);
        "rejected" the validator stopped the call before it reached the world.
    """

    step_number: StepNumber
    tool_name: str = Field(description="The tool that was called. Kept as plain text so rejected unknown names can be reported.")
    status: Literal["success", "failure", "rejected"]
    message: str = Field(description="Plain-English explanation the agent can read.")
    robot_room: EntityName = Field(description="The room the robot is in after the call.")
    held_object: EntityName | None = Field(
        default=None, description="The object the robot is holding after the call, if any."
    )
    observations: list[Observation] = Field(default_factory=list)
    human_reply: str | None = Field(
        default=None, description="The person's answer, only for ask_human."
    )
