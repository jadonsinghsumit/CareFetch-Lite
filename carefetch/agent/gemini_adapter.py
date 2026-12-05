"""Gemini behind the ModelAdapter interface, using Google's google-genai SDK.

What this file takes care of:
    * Turning our six tool schemas into Gemini function declarations.
    * Forcing Gemini to answer with a tool call every turn (mode "ANY").
    * Keeping the conversation history exactly as Gemini returned it. Newer
      Gemini models attach hidden "thought signatures" to function calls and
      reject the next request if they are missing, so we never rebuild the
      model's messages ourselves.
    * Retrying rate-limit and server errors with exponential backoff.
    * Reporting the model ID and token counts for every call.

Only one tool call runs per turn. If Gemini asks for several at once, the
first runs and the others get an error reply saying they were not run.
"""

import time
from collections.abc import Callable

from carefetch.agent.model_adapter import ModelAdapter, ModelError, ModelTurn
from carefetch.agent.settings import GeminiSettings
from carefetch.schemas.tools import TOOL_ARGUMENTS_BY_NAME

# HTTP status codes worth retrying: too many requests, and temporary server errors.
RETRYABLE_STATUS_CODES = {429, 500, 502, 503, 504}

NOT_RUN_MESSAGE = "Only one tool call per turn is allowed. This call was not run; ask for it again next turn."


def build_function_declarations(genai_types) -> list:
    """One Gemini FunctionDeclaration per tool, made from our pydantic schemas."""
    declarations = []
    for tool_name, arguments_model in TOOL_ARGUMENTS_BY_NAME.items():
        parameters_schema = _clean_schema_for_gemini(arguments_model.model_json_schema())
        description = " ".join((arguments_model.__doc__ or tool_name).split())
        declarations.append(genai_types.FunctionDeclaration(
            name=tool_name,
            description=description,
            parameters_json_schema=parameters_schema,
        ))
    return declarations


def _clean_schema_for_gemini(schema: dict) -> dict:
    """Remove the pydantic extras Gemini does not need (titles, additionalProperties).

    Our own validator still rejects extra fields, so nothing is lost.
    """
    cleaned_properties = {}
    for property_name, property_schema in schema.get("properties", {}).items():
        cleaned_properties[property_name] = {
            key: value for key, value in property_schema.items() if key != "title"
        }
    cleaned_schema = {"type": "object", "properties": cleaned_properties}
    if schema.get("required"):
        cleaned_schema["required"] = list(schema["required"])
    return cleaned_schema


class GeminiModelAdapter(ModelAdapter):
    """Talk to Gemini through the google-genai SDK."""

    def __init__(
        self,
        settings: GeminiSettings,
        client=None,
        max_retries: int = 5,
        first_retry_delay_seconds: float = 2.0,
        sleep_function: Callable[[float], None] = time.sleep,
    ):
        # Import here so the rest of the project works without the SDK installed.
        from google import genai
        from google.genai import errors as genai_errors
        from google.genai import types as genai_types

        self._types = genai_types
        self._api_error_class = genai_errors.APIError
        self.model_id = settings.model_id
        self._client = client if client is not None else genai.Client(api_key=settings.api_key)
        self._max_retries = max_retries
        self._first_retry_delay_seconds = first_retry_delay_seconds
        self._sleep = sleep_function
        self._history: list = []
        self._request_config = None

    # ------------------------------------------------------------------
    # ModelAdapter interface
    # ------------------------------------------------------------------

    def start_episode(self, system_instruction: str, first_message: str) -> None:
        genai_types = self._types
        self._history = [genai_types.Content(role="user", parts=[genai_types.Part.from_text(text=first_message)])]
        self._request_config = genai_types.GenerateContentConfig(
            system_instruction=system_instruction,
            tools=[genai_types.Tool(function_declarations=build_function_declarations(genai_types))],
            # "ANY" means: always answer with a function call, never plain text.
            tool_config=genai_types.ToolConfig(
                function_calling_config=genai_types.FunctionCallingConfig(mode="ANY")
            ),
            # We run the tools ourselves, through the validator.
            automatic_function_calling=genai_types.AutomaticFunctionCallingConfig(disable=True),
        )

    def next_turn(self) -> ModelTurn:
        response = self._generate_with_retries()
        input_tokens, output_tokens = self._read_token_counts(response)

        candidates = response.candidates or []
        model_content = candidates[0].content if candidates else None
        if model_content is None or not model_content.parts:
            # Nothing usable came back. Ask again next turn with a reminder.
            self._history.append(self._types.Content(role="model", parts=[self._types.Part.from_text(text="")]))
            return ModelTurn(tool_name=None, arguments=None, model_id=self.model_id,
                             input_tokens=input_tokens, output_tokens=output_tokens, text="(empty reply)")

        # Keep the model's message exactly as returned (thought signatures included).
        self._history.append(model_content)

        function_calls = [part.function_call for part in model_content.parts if part.function_call]
        text_parts = [part.text for part in model_content.parts if part.text and not part.thought]
        reply_text = " ".join(text_parts) or None
        if not function_calls:
            return ModelTurn(tool_name=None, arguments=None, model_id=self.model_id,
                             input_tokens=input_tokens, output_tokens=output_tokens, text=reply_text)

        first_call = function_calls[0]
        return ModelTurn(
            tool_name=first_call.name,
            arguments=dict(first_call.args or {}),
            model_id=self.model_id,
            input_tokens=input_tokens,
            output_tokens=output_tokens,
            text=reply_text,
            call_id=first_call.id,
            extra_tool_calls=tuple(function_calls[1:]),
        )

    def send_tool_result(self, turn: ModelTurn, result_payload: dict) -> None:
        genai_types = self._types
        if turn.tool_name is None:
            # The model wrote text instead of calling a tool. Remind it, as a user message.
            reminder = f"You must reply with exactly one tool call. Last result: {result_payload}"
            self._history.append(genai_types.Content(role="user", parts=[genai_types.Part.from_text(text=reminder)]))
            return

        response_parts = [genai_types.Part.from_function_response(
            name=turn.tool_name, response=result_payload, id=turn.call_id)]
        # Every function call needs an answer, including the ones we did not run.
        for extra_call in turn.extra_tool_calls:
            response_parts.append(genai_types.Part.from_function_response(
                name=extra_call.name, response={"error": NOT_RUN_MESSAGE}, id=extra_call.id))
        self._history.append(genai_types.Content(role="user", parts=response_parts))

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    def _generate_with_retries(self):
        """Call Gemini; wait and retry on rate limits and server errors."""
        if self._request_config is None:
            raise ModelError("start_episode() must be called before next_turn().")
        delay_seconds = self._first_retry_delay_seconds
        for attempt_number in range(self._max_retries + 1):
            try:
                return self._client.models.generate_content(
                    model=self.model_id, contents=self._history, config=self._request_config)
            except self._api_error_class as error:
                is_retryable = getattr(error, "code", None) in RETRYABLE_STATUS_CODES
                if not is_retryable or attempt_number == self._max_retries:
                    raise ModelError(f"Gemini request failed: {getattr(error, 'code', '?')} {error}") from error
            except Exception as error:
                # Network problems (no internet, timeouts, a proxy refusing the
                # connection) are not Gemini API errors. They are often temporary,
                # so retry them too, and end the episode cleanly if they persist.
                if attempt_number == self._max_retries:
                    raise ModelError(f"Could not reach Gemini: {type(error).__name__}: {error}") from error
            self._sleep(delay_seconds)
            delay_seconds *= 2   # exponential backoff: 2, 4, 8, 16, 32 seconds
        raise ModelError("Gemini request failed after retries.")  # not reached

    @staticmethod
    def _read_token_counts(response) -> tuple[int, int]:
        """Return (input tokens, output tokens). Thinking tokens count as output."""
        usage = response.usage_metadata
        if usage is None:
            return 0, 0
        input_tokens = usage.prompt_token_count or 0
        output_tokens = (usage.candidates_token_count or 0) + (usage.thoughts_token_count or 0)
        return input_tokens, output_tokens
