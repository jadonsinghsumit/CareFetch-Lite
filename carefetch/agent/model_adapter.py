"""The model adapter: one small interface that every language model sits behind.

The agent loop never talks to Gemini (or any other model) directly. It talks
to a ModelAdapter. That keeps three things easy:

    * swapping the model (a new model ID, or a different provider);
    * logging the model ID and token use on every call, as the plan requires;
    * testing the agent loop without network access, using ScriptedModelAdapter.

One episode with an adapter looks like this:

    adapter.start_episode(system_instruction, first_message)
    turn = adapter.next_turn()                    # the model proposes one tool call
    adapter.send_tool_result(turn, result_payload)
    turn = adapter.next_turn()
    ...
"""

from abc import ABC, abstractmethod
from dataclasses import dataclass, field


@dataclass(frozen=True)
class ModelTurn:
    """One reply from the model: normally a single tool call."""

    tool_name: str | None            # None if the model replied with text only.
    arguments: dict | None
    model_id: str                    # Logged on every call, so renamed models are noticed.
    input_tokens: int = 0
    output_tokens: int = 0
    text: str | None = None          # Any plain text the model wrote alongside.
    call_id: str | None = None       # The provider's ID for this call, if it gives one.
    extra_tool_calls: tuple = field(default=())  # Calls beyond the first; these are not run.


class ModelError(RuntimeError):
    """The model could not produce a reply, even after retries."""


class ModelAdapter(ABC):
    """Base class for every model the agent can use."""

    model_id: str = "unknown"

    @abstractmethod
    def start_episode(self, system_instruction: str, first_message: str) -> None:
        """Forget any earlier episode and begin a new conversation."""

    @abstractmethod
    def next_turn(self) -> ModelTurn:
        """Ask the model for its next tool call."""

    @abstractmethod
    def send_tool_result(self, turn: ModelTurn, result_payload: dict) -> None:
        """Give the model the result of the call it made in `turn`."""


class ScriptedModelAdapter(ModelAdapter):
    """A stand-in model that replays a fixed list of tool calls.

    Used for tests and for checks that must not need an API key. It records
    everything it was sent, so tests can check what a real model would see.
    """

    def __init__(self, planned_calls: list[tuple[str | None, dict | None]], tokens_per_turn: int = 0):
        self.model_id = "scripted"
        self._planned_calls = list(planned_calls)
        self._tokens_per_turn = tokens_per_turn
        self._next_index = 0
        self.system_instruction: str | None = None
        self.first_message: str | None = None
        self.received_results: list[dict] = []

    def start_episode(self, system_instruction: str, first_message: str) -> None:
        self.system_instruction = system_instruction
        self.first_message = first_message
        self._next_index = 0
        self.received_results = []

    def next_turn(self) -> ModelTurn:
        if self._next_index >= len(self._planned_calls):
            raise ModelError("The scripted model has no more planned calls.")
        tool_name, arguments = self._planned_calls[self._next_index]
        self._next_index += 1
        return ModelTurn(
            tool_name=tool_name,
            arguments=arguments,
            model_id=self.model_id,
            input_tokens=self._tokens_per_turn,
            output_tokens=0,
        )

    def send_tool_result(self, turn: ModelTurn, result_payload: dict) -> None:
        self.received_results.append(result_payload)
