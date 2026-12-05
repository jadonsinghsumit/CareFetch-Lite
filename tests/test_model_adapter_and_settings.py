"""Tests for the scripted model adapter and the settings loader."""

import pytest

from carefetch.agent.model_adapter import ModelError, ScriptedModelAdapter
from carefetch.agent.settings import DEFAULT_GEMINI_MODEL, MissingApiKeyError, load_gemini_settings


def test_scripted_adapter_replays_calls_in_order_and_records_results():
    adapter = ScriptedModelAdapter([("goto", {"room_name": "kitchen"}), ("scan_room", {})], tokens_per_turn=7)
    adapter.start_episode("system text", "first message")
    first_turn = adapter.next_turn()
    assert (first_turn.tool_name, first_turn.arguments) == ("goto", {"room_name": "kitchen"})
    assert first_turn.model_id == "scripted" and first_turn.input_tokens == 7
    adapter.send_tool_result(first_turn, {"result": "ok"})
    assert adapter.next_turn().tool_name == "scan_room"
    assert adapter.received_results == [{"result": "ok"}]
    with pytest.raises(ModelError):
        adapter.next_turn()


def test_scripted_adapter_restarts_on_new_episode():
    adapter = ScriptedModelAdapter([("scan_room", {})])
    adapter.start_episode("system", "first")
    adapter.next_turn()
    adapter.start_episode("system", "again")
    assert adapter.next_turn().tool_name == "scan_room"


def test_settings_read_key_and_model_from_dot_env(tmp_path, monkeypatch):
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.delenv("GEMINI_MODEL", raising=False)
    dot_env = tmp_path / ".env"
    dot_env.write_text('# comment\nGEMINI_API_KEY="secret-from-file"\nGEMINI_MODEL=gemini-test\n')
    settings = load_gemini_settings(dot_env)
    assert settings.api_key == "secret-from-file"
    assert settings.model_id == "gemini-test"


def test_environment_variable_wins_and_default_model_is_used(tmp_path, monkeypatch):
    monkeypatch.setenv("GEMINI_API_KEY", "secret-from-env")
    monkeypatch.delenv("GEMINI_MODEL", raising=False)
    settings = load_gemini_settings(tmp_path / "missing.env")
    assert settings.api_key == "secret-from-env"
    assert settings.model_id == DEFAULT_GEMINI_MODEL


def test_missing_key_gives_clear_error(tmp_path, monkeypatch):
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    with pytest.raises(MissingApiKeyError, match=".env"):
        load_gemini_settings(tmp_path / "missing.env")


def test_key_never_appears_in_settings_text(monkeypatch, tmp_path):
    monkeypatch.setenv("GEMINI_API_KEY", "do-not-print-me")
    settings = load_gemini_settings(tmp_path / "missing.env")
    assert "do-not-print-me" not in repr(settings)
    assert "do-not-print-me" not in str(settings)
