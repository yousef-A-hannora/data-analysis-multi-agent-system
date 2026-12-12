import pytest

from da_agents.config import Settings
from da_agents.llm import LLMError, OpenRouterLLM, extract_code, parse_json


def test_parse_json_raw():
    assert parse_json('{"next": "analyst"}') == {"next": "analyst"}


def test_parse_json_fenced():
    text = 'Sure!\n```json\n{"next": "reporter", "instruction": "write"}\n```\nDone.'
    assert parse_json(text) == {"next": "reporter", "instruction": "write"}


def test_parse_json_prose_wrapped():
    text = 'I think the next step is {"next": "visualizer", "reason": "need {a} chart"} ok'
    assert parse_json(text)["next"] == "visualizer"


def test_parse_json_invalid_raises():
    with pytest.raises(ValueError):
        parse_json("no json here")


def test_extract_code_fenced():
    text = "Here:\n```python\nprint(1)\n```\nthanks"
    assert extract_code(text) == "print(1)"


def test_extract_code_raw():
    assert extract_code("print(2)") == "print(2)"


def _settings(models):
    return Settings(api_key="x", models=models, max_iterations=8, max_code_retries=3, code_timeout=60)


def test_fallback_to_second_model(monkeypatch):
    calls = []

    def fake_call(self, model, system, user):
        calls.append(model)
        if model == "a:free":
            raise RuntimeError("429 rate limited")
        return "hello"

    monkeypatch.setattr(OpenRouterLLM, "_call_model", fake_call)
    llm = OpenRouterLLM(_settings(["a:free", "b:free"]), retry_delay=0)
    assert llm.complete("sys", "user") == "hello"
    assert calls == ["a:free", "b:free"]
    assert llm.last_model == "b:free"


def test_all_models_fail(monkeypatch):
    def fake_call(self, model, system, user):
        return "   "  # empty content counts as failure

    monkeypatch.setattr(OpenRouterLLM, "_call_model", fake_call)
    llm = OpenRouterLLM(_settings(["a:free", "b:free"]), retry_delay=0)
    with pytest.raises(LLMError):
        llm.complete("sys", "user")
