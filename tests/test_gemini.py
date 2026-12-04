"""Gemini transport: request translation and SSE parsing, offline via httpx.MockTransport."""

from __future__ import annotations

import asyncio
import json
import time

import httpx
import pytest

from friday.gemini import GeminiTransport, to_openai


def _sse(*chunks: dict) -> bytes:
    lines = [f"data: {json.dumps(chunk)}\n\n" for chunk in chunks]
    return ("".join(lines) + "data: [DONE]\n\n").encode()


def _run(transport: GeminiTransport, request: dict) -> list:
    async def collect():
        return [event async for event in transport.stream(request)]

    return asyncio.run(collect())


REQUEST = {
    "model": "ignored",
    "max_tokens": 256,
    "system": [{"type": "text", "text": "You are FRIDAY."}],
    "tools": [{"name": "get_weather", "description": "w", "input_schema": {"type": "object"}}],
    "messages": [{"role": "user", "content": [{"type": "text", "text": "weather?"}]}],
}


def test_streams_text_and_assembles_split_tool_arguments_with_signature():
    seen: list[dict] = []
    signature = {"google": {"thought_signature": "sig=="}}

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(json.loads(request.content))
        return httpx.Response(200, content=_sse(
            {"choices": [{"delta": {"content": "Checking. "}}]},
            {"choices": [{"delta": {"tool_calls": [{
                "index": 0, "id": "c1", "extra_content": signature,
                "function": {"name": "get_weather", "arguments": '{"city":'},
            }]}}]},
            {"choices": [{"delta": {"tool_calls": [{
                "index": 0, "function": {"arguments": ' "Paris"}'},
            }]}, "finish_reason": "tool_calls"}]},
        ))

    client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    events = _run(GeminiTransport("k1", client=client), REQUEST)

    assert [e.text for e in events if e.kind == "text"] == ["Checking. "]
    end = events[-1]
    assert end.stop_reason == "tool_use"
    assert [(c.id, c.name, c.input) for c in end.tool_calls] == [("c1", "get_weather", {"city": "Paris"})]
    body = seen[0]
    assert body["messages"][0] == {"role": "system", "content": "You are FRIDAY."}
    assert body["tools"][0]["function"]["parameters"] == {"type": "object"}

    # The next round echoes the signature; Gemini 3 rejects the call without it.
    follow_up = to_openai(
        {**REQUEST, "messages": REQUEST["messages"] + [
            {"role": "assistant", "content": end.assistant_content},
            {"role": "user", "content": [
                {"type": "tool_result", "tool_use_id": "c1", "content": "sunny", "is_error": False},
            ]},
        ]},
        model="m", reasoning_effort="minimal",
    )
    assistant, tool = follow_up["messages"][2], follow_up["messages"][3]
    assert assistant["content"] == "Checking. "
    assert assistant["tool_calls"][0]["extra_content"] == signature
    assert json.loads(assistant["tool_calls"][0]["function"]["arguments"]) == {"city": "Paris"}
    assert tool == {"role": "tool", "tool_call_id": "c1", "content": "sunny"}


def test_screenshot_result_becomes_tool_text_plus_user_image():
    body = to_openai(
        {"messages": [{"role": "user", "content": [{
            "type": "tool_result", "tool_use_id": "s1", "is_error": False,
            "content": [
                {"type": "image", "source": {"type": "base64", "media_type": "image/jpeg", "data": "QUJD"}},
                {"type": "text", "text": "Screenshot of the screen."},
            ],
        }]}]},
        model="m", reasoning_effort="minimal",
    )
    tool, image = body["messages"]
    assert tool == {"role": "tool", "tool_call_id": "s1", "content": "Screenshot of the screen."}
    assert image["content"][0]["image_url"]["url"] == "data:image/jpeg;base64,QUJD"


def test_rate_limited_key_falls_over_to_the_next_and_sticks():
    keys: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        key = request.headers["Authorization"].removeprefix("Bearer ")
        keys.append(key)
        if key == "k1":
            return httpx.Response(429, json={"error": {"message": "quota"}})
        return httpx.Response(200, content=_sse({"choices": [{"delta": {"content": "ok"}}]}))

    transport = GeminiTransport(
        "k1, k2", client=httpx.AsyncClient(transport=httpx.MockTransport(handler))
    )
    assert _run(transport, REQUEST)[-1].stop_reason == "end_turn"
    _run(transport, REQUEST)
    assert keys == ["k1", "k2", "k2"]


def test_slow_key_is_hedged_by_the_next_and_the_winner_sticks():
    keys: list[str] = []

    async def handler(request: httpx.Request) -> httpx.Response:
        key = request.headers["Authorization"].removeprefix("Bearer ")
        keys.append(key)
        if key == "slow":
            await asyncio.sleep(5)
        return httpx.Response(200, content=_sse({"choices": [{"delta": {"content": key}}]}))

    transport = GeminiTransport(
        "slow, fast",
        client=httpx.AsyncClient(transport=httpx.MockTransport(handler)),
        hedge_after=0.05,
    )
    started = time.perf_counter()
    events = _run(transport, REQUEST)
    assert time.perf_counter() - started < 2
    assert [e.text for e in events if e.kind == "text"] == ["fast"]
    _run(transport, REQUEST)
    assert keys == ["slow", "fast", "fast"]


_OVERLOADED = b'[{\n  "error": {\n    "code": 503,\n    "message": "high demand",\n    "status": "UNAVAILABLE"\n  }\n}\n]\n'


def test_overload_error_inside_a_200_stream_is_not_a_complete_answer():
    def handler(request: httpx.Request) -> httpx.Response:
        partial = _sse({"choices": [{"delta": {"content": "A mutex is a lock that"}}]})
        return httpx.Response(200, content=partial.replace(b"data: [DONE]\n\n", b"") + _OVERLOADED)

    transport = GeminiTransport("k1", client=httpx.AsyncClient(transport=httpx.MockTransport(handler)))
    seen: list[str] = []

    async def collect():
        async for event in transport.stream(REQUEST):
            seen.append(event.text)

    with pytest.raises(RuntimeError, match="mid-answer: HTTP 503"):
        asyncio.run(collect())
    assert seen == ["A mutex is a lock that"]


def test_overload_before_any_data_fails_over_to_the_next_key():
    def handler(request: httpx.Request) -> httpx.Response:
        if request.headers["Authorization"] == "Bearer k1":
            return httpx.Response(200, content=_OVERLOADED)
        return httpx.Response(200, content=_sse({"choices": [{"delta": {"content": "ok."}}]}))

    transport = GeminiTransport("k1,k2", client=httpx.AsyncClient(transport=httpx.MockTransport(handler)))
    assert [e.text for e in _run(transport, REQUEST) if e.kind == "text"] == ["ok."]


def test_error_status_raises_without_leaking_the_key():
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(400, json={"error": {"message": "bad request"}})

    transport = GeminiTransport(
        "secret-key", client=httpx.AsyncClient(transport=httpx.MockTransport(handler))
    )
    with pytest.raises(RuntimeError) as info:
        _run(transport, REQUEST)
    assert "400" in str(info.value) and "secret-key" not in str(info.value)
