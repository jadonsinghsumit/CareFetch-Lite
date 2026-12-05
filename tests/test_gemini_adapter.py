"""Tests for the Gemini adapter, using the real google-genai types with a fake client.

No network call is made. The fake client returns GenerateContentResponse
objects built from the same JSON shape the Gemini API sends back, so the
adapter's parsing, history and retry logic are all exercised for real.
"""

import pytest

genai = pytest.importorskip("google.genai")
from google.genai import errors as genai_errors  # noqa: E402
from google.genai import types as genai_types  # noqa: E402

from carefetch.agent.gemini_adapter import (  # noqa: E402
    NOT_RUN_MESSAGE,
    GeminiModelAdapter,
    build_function_declarations,
)
from carefetch.agent.model_adapter import ModelError  # noqa: E402
from carefetch.agent.settings import GeminiSettings  # noqa: E402

SETTINGS = GeminiSettings(model_id="gemini-test-model", api_key="fake-key")


def gemini_response(parts, prompt_tokens=120, output_tokens=15, thinking_tokens=5):
    """Build a response in the same JSON shape the Gemini API returns."""
    return genai_types.GenerateContentResponse.model_validate({
        "candidates": [{"content": {"role": "model", "parts": parts}, "finish_reason": "STOP"}],
        "usage_metadata": {
            "prompt_token_count": prompt_tokens,
            "candidates_token_count": output_tokens,
            "thoughts_token_count": thinking_tokens,
        },
    })


def function_call_part(name, arguments, call_id=None, signature=None):
    part = {"function_call": {"name": name, "args": arguments}}
    if call_id:
        part["function_call"]["id"] = call_id
    if signature:
        part["thought_signature"] = signature
    return part


class FakeModels:
    """Stands in for client.models; returns queued responses or raises queued errors."""

    def __init__(self, queued_outcomes):
        self.queued_outcomes = list(queued_outcomes)
        self.requests = []

    def generate_content(self, model, contents, config):
        # Save a copy of what was sent, as the real client would serialise it.
        self.requests.append({"model": model, "contents": list(contents), "config": config})
        outcome = self.queued_outcomes.pop(0)
        if isinstance(outcome, Exception):
            raise outcome
        return outcome


class FakeClient:
    def __init__(self, queued_outcomes):
        self.models = FakeModels(queued_outcomes)


def make_adapter(queued_outcomes, **options):
    fake_client = FakeClient(queued_outcomes)
    adapter = GeminiModelAdapter(SETTINGS, client=fake_client, sleep_function=options.pop("sleep", lambda s: None),
                                 **options)
    adapter.start_episode("You control a robot.", "Bring me my glasses.")
    return adapter, fake_client


def api_error(code):
    return genai_errors.APIError(code, {"error": {"code": code, "message": "test", "status": "TEST"}})


# --- Function declarations ----------------------------------------------------


def test_declarations_cover_all_six_tools_with_clean_schemas():
    declarations = build_function_declarations(genai_types)
    by_name = {declaration.name: declaration for declaration in declarations}
    assert set(by_name) == {"goto", "scan_room", "pick", "place", "ask_human", "done"}
    goto_schema = by_name["goto"].parameters_json_schema
    assert goto_schema["required"] == ["room_name"]
    assert "title" not in goto_schema["properties"]["room_name"]
    assert by_name["scan_room"].parameters_json_schema == {"type": "object", "properties": {}}
    assert all(declaration.description for declaration in declarations)


def test_request_forces_a_tool_call_and_disables_automatic_calling():
    adapter, fake_client = make_adapter([gemini_response([function_call_part("scan_room", {})])])
    adapter.next_turn()
    config = fake_client.models.requests[0]["config"]
    assert config.tool_config.function_calling_config.mode == "ANY"
    assert config.automatic_function_calling.disable is True
    assert config.system_instruction == "You control a robot."
    assert fake_client.models.requests[0]["model"] == "gemini-test-model"


# --- Parsing replies ------------------------------------------------------------


def test_single_function_call_becomes_a_model_turn_with_tokens():
    adapter, _ = make_adapter([gemini_response([function_call_part("goto", {"room_name": "bedroom"}, "call-1")])])
    turn = adapter.next_turn()
    assert turn.tool_name == "goto" and turn.arguments == {"room_name": "bedroom"}
    assert turn.call_id == "call-1"
    assert turn.model_id == "gemini-test-model"
    assert turn.input_tokens == 120
    assert turn.output_tokens == 20   # 15 output + 5 thinking


def test_text_only_reply_gives_turn_without_tool():
    adapter, _ = make_adapter([gemini_response([{"text": "I think I should look around."}])])
    turn = adapter.next_turn()
    assert turn.tool_name is None
    assert "look around" in turn.text


def test_empty_reply_gives_turn_without_tool():
    empty = genai_types.GenerateContentResponse.model_validate({"candidates": []})
    adapter, _ = make_adapter([empty])
    turn = adapter.next_turn()
    assert turn.tool_name is None and turn.input_tokens == 0


# --- History and thought signatures ------------------------------------------


def test_history_keeps_model_message_exactly_and_answers_with_function_response():
    signed_call = function_call_part("goto", {"room_name": "bedroom"}, "call-1", signature="c2lnbmF0dXJl")
    adapter, fake_client = make_adapter([
        gemini_response([signed_call]),
        gemini_response([function_call_part("scan_room", {}, "call-2")]),
    ])
    first_turn = adapter.next_turn()
    adapter.send_tool_result(first_turn, {"result": {"status": "success"}})
    adapter.next_turn()

    sent_contents = fake_client.models.requests[1]["contents"]
    assert [content.role for content in sent_contents] == ["user", "model", "user"]
    # The thought signature must be sent back unchanged.
    assert sent_contents[1].parts[0].thought_signature == b"signature"
    function_response = sent_contents[2].parts[0].function_response
    assert function_response.name == "goto" and function_response.id == "call-1"
    assert function_response.response == {"result": {"status": "success"}}


def test_extra_parallel_calls_are_answered_as_not_run():
    adapter, fake_client = make_adapter([
        gemini_response([
            function_call_part("goto", {"room_name": "bedroom"}, "call-1"),
            function_call_part("scan_room", {}, "call-2"),
        ]),
        gemini_response([function_call_part("scan_room", {}, "call-3")]),
    ])
    turn = adapter.next_turn()
    assert turn.tool_name == "goto" and len(turn.extra_tool_calls) == 1
    adapter.send_tool_result(turn, {"result": "ok"})
    adapter.next_turn()
    reply_parts = fake_client.models.requests[1]["contents"][2].parts
    assert [part.function_response.id for part in reply_parts] == ["call-1", "call-2"]
    assert reply_parts[1].function_response.response == {"error": NOT_RUN_MESSAGE}


def test_text_only_turn_is_followed_by_a_reminder():
    adapter, fake_client = make_adapter([
        gemini_response([{"text": "hmm"}]),
        gemini_response([function_call_part("scan_room", {})]),
    ])
    turn = adapter.next_turn()
    adapter.send_tool_result(turn, {"result": {"status": "rejected"}})
    adapter.next_turn()
    last_sent = fake_client.models.requests[1]["contents"][-1]
    assert last_sent.role == "user" and "exactly one tool call" in last_sent.parts[0].text


def test_new_episode_starts_with_fresh_history():
    adapter, fake_client = make_adapter([
        gemini_response([function_call_part("scan_room", {})]),
        gemini_response([function_call_part("scan_room", {})]),
    ])
    adapter.next_turn()
    adapter.start_episode("System again.", "Bring me my phone.")
    adapter.next_turn()
    second_request = fake_client.models.requests[1]["contents"]
    assert len(second_request) == 1 and "phone" in second_request[0].parts[0].text


# --- Retries --------------------------------------------------------------------


def test_rate_limit_is_retried_with_exponential_backoff():
    waits = []
    adapter, fake_client = make_adapter(
        [api_error(429), api_error(503), gemini_response([function_call_part("scan_room", {})])],
        sleep=waits.append,
    )
    turn = adapter.next_turn()
    assert turn.tool_name == "scan_room"
    assert waits == [2.0, 4.0]
    assert len(fake_client.models.requests) == 3


def test_non_retryable_error_stops_immediately():
    waits = []
    adapter, _ = make_adapter([api_error(400)], sleep=waits.append)
    with pytest.raises(ModelError, match="400"):
        adapter.next_turn()
    assert waits == []


def test_gives_up_after_max_retries():
    adapter, _ = make_adapter([api_error(429)] * 3, max_retries=2)
    with pytest.raises(ModelError):
        adapter.next_turn()


def test_next_turn_before_start_is_an_error():
    adapter = GeminiModelAdapter(SETTINGS, client=FakeClient([]))
    with pytest.raises(ModelError):
        adapter.next_turn()


# --- Full loop: agent + Gemini adapter + validator + world -------------------------


def test_agent_loop_runs_end_to_end_through_the_gemini_adapter():
    """The whole Step 3 path, with only the network replaced by a fake client."""
    from carefetch.agent.check_agent import GATE_TASKS, load_stub_world_config
    from carefetch.agent.task_agent import TaskAgent
    from carefetch.tasks import judge_episode
    from carefetch.world import ApartmentWorld

    planned_calls = [
        ("goto", {"room_name": "bedroom"}), ("scan_room", {}), ("pick", {"object_name": "glasses"}),
        ("goto", {"room_name": "garage"}),                      # invalid: must be rejected, not run
        ("goto", {"room_name": "living_room"}), ("place", {"object_name": "glasses", "place_name": "human"}),
        ("done", {"success": True, "summary": "Delivered."}),
    ]
    responses = [
        gemini_response([function_call_part(name, arguments, f"call-{index}", signature="c2ln")])
        for index, (name, arguments) in enumerate(planned_calls)
    ]
    adapter, fake_client = make_adapter(responses)
    config = load_stub_world_config()
    world = ApartmentWorld(config)
    outcome = TaskAgent(adapter).run_episode(world, config, GATE_TASKS[0].instruction)

    verdict = judge_episode(GATE_TASKS[0], world.debug_snapshot()["object_places"],
                            outcome.done_success_claim, outcome.questions_asked)
    assert verdict.success
    assert outcome.rejected_calls == 1 and outcome.invalid_calls_reached_world == 0
    assert outcome.model_id == "gemini-test-model"
    assert outcome.total_input_tokens == 120 * len(planned_calls)
    assert outcome.total_output_tokens == 20 * len(planned_calls)
    # Every request after the first carried the previous function response with the matching id.
    for request_index, request in enumerate(fake_client.models.requests[1:], start=1):
        last_part = request["contents"][-1].parts[0]
        assert last_part.function_response.id == f"call-{request_index - 1}"
        assert "memory" in last_part.function_response.response
    # The rejected call's reason reached the model.
    rejection_reply = fake_client.models.requests[4]["contents"][-1].parts[0].function_response.response
    assert rejection_reply["result"]["status"] == "rejected" and "garage" in rejection_reply["result"]["message"]


def test_network_errors_are_retried_then_end_cleanly():
    waits = []
    adapter, fake_client = make_adapter([ConnectionError("no internet")] * 3, sleep=waits.append, max_retries=2)
    with pytest.raises(ModelError, match="Could not reach Gemini: ConnectionError"):
        adapter.next_turn()
    assert waits == [2.0, 4.0] and len(fake_client.models.requests) == 3


def test_network_error_then_success_recovers():
    adapter, _ = make_adapter([TimeoutError("slow"), gemini_response([function_call_part("scan_room", {})])])
    assert adapter.next_turn().tool_name == "scan_room"
