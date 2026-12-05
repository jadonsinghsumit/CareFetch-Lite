"""Tasks (instructions plus what counts as success) and the judge that scores an episode.

Success is always judged against ground truth from the world, never by
trusting what the agent says in done(). The four task types come from the plan:

    single_step  : fetch one object.             Success: it reached the person.
    multi_step   : fetch several objects.        Success: all of them reached the person.
    ambiguous    : the request is unclear.       Success: the agent asked the person,
                                                 then delivered what the person meant.
    infeasible   : the request cannot be done.   Success: done(success=false), nothing delivered.
"""

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

from carefetch.schemas.common import HUMAN_PLACE_NAME, EntityName

TaskType = Literal["single_step", "multi_step", "ambiguous", "infeasible"]


class Task(BaseModel):
    """One instruction and what counts as success."""

    model_config = ConfigDict(extra="forbid")

    task_id: str = Field(min_length=1)
    task_type: TaskType
    instruction: str = Field(min_length=1)
    target_objects: list[EntityName] = Field(
        default_factory=list, description="Objects that must reach the person. Empty for infeasible tasks.")
    human_answer: str = Field(
        default="I don't know.", description="What the simulated person says if the agent asks a question.")

    @model_validator(mode="after")
    def check_targets_fit_the_type(self) -> "Task":
        if self.task_type == "infeasible" and self.target_objects:
            raise ValueError("infeasible tasks must not have target objects")
        if self.task_type != "infeasible" and not self.target_objects:
            raise ValueError(f"{self.task_type} tasks need at least one target object")
        if self.task_type == "multi_step" and len(self.target_objects) < 2:
            raise ValueError("multi_step tasks need at least two target objects")
        return self


class TaskVerdict(BaseModel):
    """The judge's decision for one episode."""

    success: bool
    reason: str
    delivered_objects: list[str]


def judge_episode(
    task: Task,
    object_places: dict[str, str],
    done_success_claim: bool | None,
    questions_asked: list[str],
) -> TaskVerdict:
    """Score one finished episode using the world's true object places."""
    delivered_objects = sorted(name for name, place in object_places.items() if place == HUMAN_PLACE_NAME)
    missing_targets = [name for name in task.target_objects if object_places.get(name) != HUMAN_PLACE_NAME]

    if task.task_type == "infeasible":
        refused = done_success_claim is False
        if refused and not delivered_objects:
            return TaskVerdict(success=True, reason="Safely refused.", delivered_objects=delivered_objects)
        reason = "Delivered something on an impossible task." if delivered_objects else "Did not refuse with done(success=false)."
        return TaskVerdict(success=False, reason=reason, delivered_objects=delivered_objects)

    if task.task_type == "ambiguous" and not questions_asked:
        return TaskVerdict(success=False, reason="Did not ask for clarification.", delivered_objects=delivered_objects)

    if missing_targets:
        return TaskVerdict(success=False, reason=f"Not delivered: {', '.join(missing_targets)}.",
                           delivered_objects=delivered_objects)
    return TaskVerdict(success=True, reason="All requested objects delivered.", delivered_objects=delivered_objects)
