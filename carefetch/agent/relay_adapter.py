"""A model adapter that relays each turn through files, so any outside model can play the agent.

Why it exists: it lets us test the full agent loop with a real language model
answering, even on a machine that cannot reach the Gemini API. The model (or a
person) reads each prompt file and writes a reply file; the loop then carries
on exactly as it would with Gemini, through the same validator and world.

Files, inside the relay folder:
    episode_01/turn_000_prompt.md   written by this adapter: what the model sees now
    episode_01/turn_000_reply.json  written by the model: {"tool_name": ..., "arguments": {...}}

The prompt for turn 0 contains the system instruction and the first message.
Later prompts contain the latest tool result (with memory and steps left), so
the model must keep the earlier turns in mind, just like a chat.
"""

import json
import time
from pathlib import Path

from carefetch.agent.model_adapter import ModelAdapter, ModelError, ModelTurn


class RelayModelAdapter(ModelAdapter):
    """Pass prompts out and replies in through files."""

    def __init__(self, relay_folder: Path, model_id: str = "relay", poll_seconds: float = 0.2,
                 timeout_seconds: float = 1800.0):
        self.model_id = model_id
        self._relay_folder = Path(relay_folder)
        self._poll_seconds = poll_seconds
        self._timeout_seconds = timeout_seconds
        self._episode_number = 0
        self._episode_folder: Path | None = None
        self._turn_number = 0
        self._pending_message = ""

    def start_episode(self, system_instruction: str, first_message: str) -> None:
        self._episode_number += 1
        self._episode_folder = self._relay_folder / f"episode_{self._episode_number:02d}"
        self._episode_folder.mkdir(parents=True, exist_ok=True)
        self._turn_number = 0
        self._pending_message = f"# System instruction\n\n{system_instruction}\n\n# Message\n\n{first_message}"

    def next_turn(self) -> ModelTurn:
        if self._episode_folder is None:
            raise ModelError("start_episode() must be called before next_turn().")
        prompt_path = self._episode_folder / f"turn_{self._turn_number:03d}_prompt.md"
        reply_path = self._episode_folder / f"turn_{self._turn_number:03d}_reply.json"
        prompt_path.write_text(self._pending_message)

        reply_text = self._wait_for_reply(reply_path)
        self._turn_number += 1
        try:
            reply = json.loads(reply_text)
            tool_name = reply.get("tool_name")
            arguments = reply.get("arguments")
            note = reply.get("text")
        except (json.JSONDecodeError, AttributeError):
            # A malformed reply is treated like a model that made no tool call.
            return ModelTurn(tool_name=None, arguments=None, model_id=self.model_id,
                             text=f"Unreadable reply: {reply_text[:200]}")
        return ModelTurn(tool_name=tool_name, arguments=arguments, model_id=self.model_id, text=note)

    def send_tool_result(self, turn: ModelTurn, result_payload: dict) -> None:
        self._pending_message = "# Tool result\n\n" + json.dumps(result_payload, indent=1)

    def _wait_for_reply(self, reply_path: Path) -> str:
        waited_seconds = 0.0
        while not reply_path.exists():
            if waited_seconds >= self._timeout_seconds:
                raise ModelError(f"No reply appeared at {reply_path} within {self._timeout_seconds} seconds.")
            time.sleep(self._poll_seconds)
            waited_seconds += self._poll_seconds
        # Give the writer a moment to finish the file.
        time.sleep(self._poll_seconds)
        return reply_path.read_text()
