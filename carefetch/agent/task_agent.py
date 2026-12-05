"""The task agent: a ReAct-style loop of "model proposes, validator checks, world acts".

One turn of the loop:
    1. The model proposes one tool call (it may "think" inside the model first).
    2. The validator checks it. A rejected call never reaches the world;
       it is recorded as a rejected step and the model sees why.
    3. An accepted call runs in the world.
    4. The belief tracker updates its memory from the result.
    5. The model receives the result plus the current memory text.

The episode stops when the agent calls done, when 25 steps are used, when the
token budget runs out, or when the model fails even after retries.
"""

from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Protocol

from carefetch.agent.model_adapter import ModelAdapter, ModelError, ModelTurn
from carefetch.agent.prompts import build_first_message, build_system_instruction
from carefetch.agent.validator import NO_TOOL_CALL_NAME, ToolCallValidator
from carefetch.schemas.tools import ToolCall, ToolResult
from carefetch.schemas.world import WorldConfig
from carefetch.world.apartment import ApartmentWorld, PublicState

# Default token budget for one episode (input + output). The plan estimates
# about 10 calls of ~3,300 tokens each, so this leaves room for longer episodes.
DEFAULT_TOKEN_LIMIT = 80_000


class BeliefTracker(Protocol):
    """What the agent needs from a belief manager (Step 4 provides B1, B2 and B3)."""

    variant: str

    def memory_text(self) -> str:
        """The memory block shown to the model."""

    def before_action(self, tool_call: ToolCall, public_state: PublicState) -> None:
        """Called just before an accepted call runs (B3 writes its prediction here)."""

    def after_action(self, tool_call: ToolCall | None, result: ToolResult) -> None:
        """Called after every step, including rejected ones."""


class NoMemoryTracker:
    """Keeps nothing. Used when no belief manager is plugged in."""

    variant = "none"

    def memory_text(self) -> str:
        return "No memory is kept in this setup. Rely on the latest tool results."

    def before_action(self, tool_call: ToolCall, public_state: PublicState) -> None:
        pass

    def after_action(self, tool_call: ToolCall | None, result: ToolResult) -> None:
        pass


@dataclass
class StepRecord:
    """Everything about one step, for the JSONL trace."""

    step_number: int
    proposed_tool: str | None
    proposed_arguments: dict | None
    model_text: str | None
    model_id: str
    input_tokens: int
    output_tokens: int
    accepted: bool
    validator_message: str
    result: dict
    memory_text: str


@dataclass
class EpisodeOutcome:
    """Summary of one episode. Task success is judged separately, against ground truth."""

    stop_reason: str                      # "done", "step_limit", "token_limit" or "model_error"
    steps_used: int
    total_input_tokens: int
    total_output_tokens: int
    rejected_calls: int
    invalid_calls_reached_world: int      # must stay 0: the validator should catch everything
    done_success_claim: bool | None       # what the agent said in done(), if it called done
    done_summary: str | None
    questions_asked: list[str]
    model_id: str
    belief_variant: str
    error_message: str | None = None
    step_records: list[StepRecord] = field(default_factory=list)


class TaskAgent:
    """Runs one instruction to the end, using a model, the validator and a belief tracker."""

    def __init__(
        self,
        model_adapter: ModelAdapter,
        belief_tracker: BeliefTracker | None = None,
        token_limit: int = DEFAULT_TOKEN_LIMIT,
    ):
        self._model = model_adapter
        self._belief = belief_tracker or NoMemoryTracker()
        self._token_limit = token_limit

    def run_episode(
        self,
        world: ApartmentWorld,
        config: WorldConfig,
        instruction: str,
        on_step: Callable[[StepRecord], None] | None = None,
    ) -> EpisodeOutcome:
        """Run the instruction in the given world until the episode stops."""
        validator = ToolCallValidator(config)
        max_steps = world.MAX_STEPS
        self._model.start_episode(
            build_system_instruction(config, max_steps),
            build_first_message(instruction, world.public_state.robot_room, self._belief.memory_text()),
        )

        outcome = EpisodeOutcome(
            stop_reason="step_limit", steps_used=0, total_input_tokens=0, total_output_tokens=0,
            rejected_calls=0, invalid_calls_reached_world=0, done_success_claim=None, done_summary=None,
            questions_asked=[], model_id=self._model.model_id, belief_variant=self._belief.variant,
        )

        while not world.public_state.terminated:
            # Stop before asking the model again if the token budget is used up.
            if outcome.total_input_tokens + outcome.total_output_tokens >= self._token_limit:
                outcome.stop_reason = "token_limit"
                break

            try:
                model_turn = self._model.next_turn()
            except ModelError as error:
                outcome.stop_reason, outcome.error_message = "model_error", str(error)
                break
            outcome.model_id = model_turn.model_id
            outcome.total_input_tokens += model_turn.input_tokens
            outcome.total_output_tokens += model_turn.output_tokens

            result, accepted, validator_message, tool_call = self._run_one_call(
                world, validator, model_turn, outcome)
            self._belief.after_action(tool_call, result)
            if accepted and tool_call.tool_name == "ask_human":
                outcome.questions_asked.append(tool_call.arguments.question)
            if accepted and tool_call.tool_name == "done":
                outcome.done_success_claim = tool_call.arguments.success
                outcome.done_summary = tool_call.arguments.summary

            step_record = StepRecord(
                step_number=result.step_number,
                proposed_tool=model_turn.tool_name,
                proposed_arguments=model_turn.arguments,
                model_text=model_turn.text,
                model_id=model_turn.model_id,
                input_tokens=model_turn.input_tokens,
                output_tokens=model_turn.output_tokens,
                accepted=accepted,
                validator_message=validator_message,
                result=result.model_dump(),
                memory_text=self._belief.memory_text(),
            )
            outcome.step_records.append(step_record)
            if on_step is not None:
                on_step(step_record)

            if world.public_state.terminated:
                break
            steps_left = max_steps - world.public_state.step_number
            self._model.send_tool_result(model_turn, {
                "result": result.model_dump(exclude_none=True),
                "memory": step_record.memory_text,
                "steps_left": steps_left,
            })

        outcome.steps_used = world.public_state.step_number
        if world.public_state.terminated and outcome.done_summary is not None:
            outcome.stop_reason = "done"
        return outcome

    def _run_one_call(self, world, validator, model_turn: ModelTurn, outcome: EpisodeOutcome):
        """Validate one proposed call and either run it or record the rejection."""
        decision = validator.check(model_turn.tool_name, model_turn.arguments, world.public_state)
        tool_name_for_trace = model_turn.tool_name or NO_TOOL_CALL_NAME

        if not decision.accepted:
            outcome.rejected_calls += 1
            return world.record_rejection(tool_name_for_trace, decision.message), False, decision.message, None

        self._belief.before_action(decision.tool_call, world.public_state)
        try:
            result = world.step(decision.tool_call)
        except ValueError as error:
            # The world refused a call the validator accepted. This should never
            # happen; it is counted because the Step 5 gate requires zero.
            outcome.invalid_calls_reached_world += 1
            outcome.rejected_calls += 1
            message = f"Rejected: {error}"
            return world.record_rejection(tool_name_for_trace, message), False, message, None
        return result, True, decision.message, decision.tool_call
