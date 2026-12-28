import asyncio
import sys
import types

from friday import backend_comparison as comparison
from friday.brain import LLMEvent, ToolCall, configured_transport


class FakeTransport:
    def __init__(self, response="", calls=()):
        self.response, self.calls = response, calls

    async def stream(self, request):
        yield LLMEvent(kind="text", text=self.response)
        yield LLMEvent(kind="turn_end", tool_calls=self.calls)


def test_fixed_suite_scores_quality_and_tool_routing():
    arithmetic = comparison.TASKS[0]
    result = asyncio.run(comparison.observe(
        FakeTransport('{"net":220,"vat":41.8,"gross":261.8}'), arithmetic
    ))
    assert result["quality_pass"] is True
    assert result["routing_pass"] is None

    route = comparison.TASKS[2]
    result = asyncio.run(comparison.observe(
        FakeTransport(calls=(ToolCall("1", "list_processes", {}),)), route
    ))
    assert result["routing_pass"] is True
    assert result["quality_pass"] is None


def test_backend_selection_defaults_to_gemini_and_validates(monkeypatch):
    import pytest

    from friday import local_transformers

    class StubTransformersTransport:
        def __init__(self, model):
            self.model = model

    monkeypatch.setattr(local_transformers, "TransformersTransport", StubTransformersTransport)
    monkeypatch.delenv("FRIDAY_LLM_BACKEND", raising=False)
    monkeypatch.setenv("GEMINI_API_KEY", "key-a, key-b")
    assert configured_transport().__class__.__name__ == "GeminiTransport"
    monkeypatch.setenv("FRIDAY_LLM_BACKEND", "anthropic")
    monkeypatch.setenv("ANTHROPIC_API_KEY", "test-key")
    # Importing the real SDK builds ~550 pydantic models (seconds); selection
    # only needs the constructor, so stand in for it.
    monkeypatch.setitem(
        sys.modules, "anthropic", types.SimpleNamespace(AsyncAnthropic=lambda **kw: object())
    )
    assert configured_transport().__class__.__name__ == "AnthropicTransport"
    monkeypatch.setenv("FRIDAY_LLM_BACKEND", "transformers")
    monkeypatch.setenv("FRIDAY_LOCAL_MODEL", "test/model")
    assert configured_transport().model == "test/model"
    monkeypatch.setenv("FRIDAY_LLM_BACKEND", "gpt")
    with pytest.raises(SystemExit):
        configured_transport()
