"""Schemas for the belief state: what the agent thinks it knows about the world.

The belief state holds one entry per object, saying where the agent thinks
the object is and how sure it is. The three experiment variants use the
same schema but fill it in differently:

    B1  no memory     : the belief state is always empty.
    B2  basic memory  : remembers the last place it saw each object,
                        always with confidence 1.0, and never doubts it.
    B3  uncertainty-aware: confidence goes down as the entry gets older,
                        contradictions mark an entry as doubtful, and after
                        every action the agent checks whether the result
                        matched what it expected.

The update rules themselves come in Step 4. This file only fixes the shape
of the data so every component agrees on it.
"""

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

from carefetch.schemas.common import EntityName, Probability, StepNumber

# Where a piece of information came from.
#   "scan"          the robot saw it with scan_room
#   "action_result" a tool result told us (for example, pick worked)
#   "human"         the person told us
#   "prior"         a starting guess (for example, "medicine is usually in the bathroom")
#   "prediction"    what we expect after our own action, not yet checked
BeliefSource = Literal["scan", "action_result", "human", "prior", "prediction"]

# How much the agent should trust the entry right now.
#   "valid"        recent and not contradicted
#   "stale"        old enough that it should be checked again
#   "contradicted" new evidence disagrees with it
BeliefValidity = Literal["valid", "stale", "contradicted"]

BeliefVariant = Literal["B1", "B2", "B3"]


class BeliefEntry(BaseModel):
    """What the agent believes about one object."""

    model_config = ConfigDict(extra="forbid")

    object_name: EntityName
    believed_place: EntityName | None = Field(
        description="Room name, 'robot' if the robot holds it, 'human' if delivered, or None if unknown."
    )
    confidence: Probability = Field(description="How sure the agent is, from 0 (no idea) to 1 (certain).")
    last_seen_step: StepNumber | None = Field(
        default=None, description="The step when this was last confirmed, or None if never seen."
    )
    source: BeliefSource
    validity: BeliefValidity = "valid"

    # Predict-and-verify (used by B3): before an action, write down what you
    # expect; after the action, record whether it was confirmed.
    expected_place: EntityName | None = Field(
        default=None, description="Where the agent expects the object to be after its last action."
    )
    verified: bool | None = Field(
        default=None,
        description="True if the expectation was confirmed, False if it was wrong, None if not checked yet.",
    )

    @model_validator(mode="after")
    def check_entry_makes_sense(self) -> "BeliefEntry":
        # If we have no idea where the object is, we cannot be confident about it.
        if self.believed_place is None and self.confidence > 0.0:
            raise ValueError("confidence must be 0 when believed_place is unknown (None)")
        # You can only verify an expectation that was actually made.
        if self.verified is not None and self.expected_place is None:
            raise ValueError("verified can only be set when expected_place is set")
        return self


class BeliefState(BaseModel):
    """All of the agent's beliefs at one step of an episode."""

    model_config = ConfigDict(extra="forbid")

    variant: BeliefVariant
    current_step: StepNumber = 0
    entries: dict[EntityName, BeliefEntry] = Field(
        default_factory=dict, description="One entry per object, keyed by object name."
    )

    @model_validator(mode="after")
    def check_state_makes_sense(self) -> "BeliefState":
        for object_name, entry in self.entries.items():
            # The dictionary key and the entry must name the same object.
            if object_name != entry.object_name:
                raise ValueError(f"key '{object_name}' does not match entry for '{entry.object_name}'")
            # A belief cannot come from the future.
            if entry.last_seen_step is not None and entry.last_seen_step > self.current_step:
                raise ValueError(f"'{object_name}' was last seen after the current step")
        # B1 means "no memory", so it must never store anything.
        if self.variant == "B1" and self.entries:
            raise ValueError("variant B1 (no memory) must have no entries")
        return self
