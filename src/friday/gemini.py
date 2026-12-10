"""Gemini reasoning transport over Google's OpenAI-compatible endpoint.

`brain.build_request()` produces Anthropic-shaped requests and `brain.complete()`
echoes `assistant_content` back as the next round's assistant message. This
transport translates both directions, so the turn loop stays provider-neutral.

Gemini 3 rejects a follow-up request whose function calls lost their thought
signatures. Each streamed tool call's `extra_content` is therefore kept on its
`tool_use` block and sent back unchanged.

`GEMINI_API_KEY` may hold several comma-separated keys. A key that answers 429
or 503 hands the request to the next key, and a request that shows no data
after `HEDGE_AFTER_S` is raced against the next key; the first to answer wins.
"""

from __future__ import annotations

import asyncio
import json
import os
from collections.abc import AsyncIterator
from typing import Any

import httpx

from friday.brain import LLMEvent, ToolCall

URL = "https://generativelanguage.googleapis.com/v1beta/openai/chat/completions"
DEFAULT_GEMINI_MODEL = "gemini-3.5-flash-lite"
# "minimal" is the lowest level Flash-Lite accepts ("none" is a 400). Voice
# turns want the first token, not deliberation.
DEFAULT_REASONING_EFFORT = "minimal"
_RETRY_STATUSES = {429, 503}
# Healthy first data arrives in 0.5-1.2 s (tool calls up to ~3 s); the free
# tier sometimes holds an identical request for 12-54 s.
HEDGE_AFTER_S = 1.5


class _HTTPError(Exception):
    def __init__(self, status: int, detail: str) -> None:
        super().__init__(status, detail)
        self.status = status
        self.detail = detail


def _stream_error(lines: list[str]) -> _HTTPError:
    """The error a stream carried in place of SSE data (status 502 if unparsable)."""
    detail = "\n".join(lines)
    try:
        payload = json.loads(detail)
        error = (payload[0] if isinstance(payload, list) else payload)["error"]
        return _HTTPError(int(error["code"]), str(error.get("message", ""))[:500])
    except (ValueError, KeyError, IndexError, TypeError):
        return _HTTPError(502, detail[:500] or "stream ended before any data")


def _text(content: Any) -> str:
    if isinstance(content, str):
        return content
    return "\n".join(
        block.get("text", "") for block in content or () if block.get("type") == "text"
    )


def _image_parts(content: Any) -> list[dict]:
    if isinstance(content, str):
        return []
    parts = []
    for block in content or ():
        source = block.get("source") or {}
        if block.get("type") == "image" and source.get("type") == "base64":
            url = f"data:{source['media_type']};base64,{source['data']}"
            parts.append({"type": "image_url", "image_url": {"url": url}})
    return parts


def _assistant_message(content: Any) -> dict:
    if isinstance(content, str):
        return {"role": "assistant", "content": content}
    message: dict = {"role": "assistant", "content": _text(content) or None}
    calls = [
        {
            "id": block["id"],
            "type": "function",
            "function": {"name": block["name"], "arguments": json.dumps(block["input"])},
            **({"extra_content": block["extra_content"]} if block.get("extra_content") else {}),
        }
        for block in content
        if block.get("type") == "tool_use"
    ]
    if calls:
        message["tool_calls"] = calls
    return message


def _user_messages(content: Any) -> list[dict]:
    if isinstance(content, str):
        return [{"role": "user", "content": content}]
    messages: list[dict] = []
    images: list[dict] = []
    for block in content:
        if block.get("type") != "tool_result":
            continue
        text = _text(block.get("content"))
        if block.get("is_error"):
            text = f"Error: {text}"
        messages.append({"role": "tool", "tool_call_id": block["tool_use_id"], "content": text})
        images.extend(_image_parts(block.get("content")))
    # Tool messages carry text only; screenshots follow as one user message.
    if images:
        messages.append({"role": "user", "content": images})
    text = _text([b for b in content if b.get("type") == "text"])
    parts = _image_parts(content)
    if parts:
        messages.append({"role": "user", "content": [{"type": "text", "text": text}, *parts]})
    elif text:
        messages.append({"role": "user", "content": text})
    return messages


def to_openai(request: dict, *, model: str, reasoning_effort: str) -> dict:
    """Translate a `brain.build_request()` dict into a chat-completions body."""
    system = "\n".join(block["text"] for block in request.get("system", ()))
    messages: list[dict] = [{"role": "system", "content": system}] if system else []
    for message in request.get("messages", ()):
        if message["role"] == "assistant":
            messages.append(_assistant_message(message["content"]))
        else:
            messages.extend(_user_messages(message["content"]))
    body: dict = {
        "model": model,
        "stream": True,
        "reasoning_effort": reasoning_effort,
        "max_tokens": request.get("max_tokens", 4096),
        "messages": messages,
    }
    if request.get("tools"):
        body["tools"] = [
            {
                "type": "function",
                "function": {
                    "name": tool["name"],
                    "description": tool.get("description", ""),
                    "parameters": tool["input_schema"],
                },
            }
            for tool in request["tools"]
        ]
        # Anthropic's {"type": "none"} is chat-completions' "none": answer
        # in text with the tools still declared, so earlier calls stay valid.
        if (request.get("tool_choice") or {}).get("type") == "none":
            body["tool_choice"] = "none"
    return body


class GeminiTransport:
    """Streams one Gemini completion per `stream()` call."""

    def __init__(
        self,
        api_keys: str,
        *,
        model: str | None = None,
        reasoning_effort: str | None = None,
        client: httpx.AsyncClient | None = None,
        hedge_after: float = HEDGE_AFTER_S,
    ) -> None:
        self._keys = [key.strip() for key in api_keys.split(",") if key.strip()]
        if not self._keys:
            raise ValueError("GEMINI_API_KEY holds no key")
        self.model = (
            model or os.environ.get("FRIDAY_GEMINI_MODEL", "").strip() or DEFAULT_GEMINI_MODEL
        )
        self._effort = (
            reasoning_effort
            or os.environ.get("FRIDAY_GEMINI_REASONING", "").strip()
            or DEFAULT_REASONING_EFFORT
        )
        # One pooled client kept alive across turns: a fresh TLS handshake
        # costs ~60 ms, and httpx drops idle connections after 5 s by default.
        self._client = client or httpx.AsyncClient(
            timeout=httpx.Timeout(60.0, connect=5.0),
            limits=httpx.Limits(keepalive_expiry=120.0),
        )
        self._key_index = 0
        self._hedge_after = hedge_after

    async def _connect(self, key: str, body: dict) -> tuple[httpx.Response, Any, str]:
        """Open one stream and read up to its first SSE data line."""
        request = self._client.build_request(
            "POST", URL, json=body, headers={"Authorization": f"Bearer {key}"}
        )
        response = await self._client.send(request, stream=True)
        try:
            if response.status_code != 200:
                detail = (await response.aread()).decode(errors="replace")[:500]
                raise _HTTPError(response.status_code, detail)
            lines = response.aiter_lines()
            body_lines: list[str] = []
            async for line in lines:
                if line.startswith("data:"):
                    return response, lines, line
                body_lines.append(line)
            raise _stream_error(body_lines)
        except BaseException:
            await response.aclose()
            raise

    async def _first_stream(self, body: dict) -> tuple[httpx.Response, Any, str]:
        """Return the first key's stream that produces data.

        Free-tier latency is erratic: one request measured 0.6 s and the
        identical next one 12.5 s. A request with no data after `hedge_after`
        seconds is raced against the next key; a 429/503 moves on at once.
        """
        count = len(self._keys)
        order = [(self._key_index + i) % count for i in range(count)]
        pending: dict[asyncio.Task, int] = {}
        error: _HTTPError | None = None

        started = 0

        def start_next() -> None:
            nonlocal started
            index = order[started]
            started += 1
            pending[asyncio.create_task(self._connect(self._keys[index], body))] = index

        start_next()
        try:
            while pending:
                done, _ = await asyncio.wait(
                    pending,
                    timeout=self._hedge_after if started < count else None,
                    return_when=asyncio.FIRST_COMPLETED,
                )
                if not done:
                    start_next()
                    continue
                for task in done:
                    index = pending.pop(task)
                    exc = task.exception()
                    if exc is None:
                        self._key_index = index
                        winner = task.result()
                        for other in done - {task}:
                            if other.exception() is None:
                                await other.result()[0].aclose()
                        return winner
                    if not isinstance(exc, _HTTPError) or exc.status not in _RETRY_STATUSES:
                        raise exc
                    error = exc
                    if started < count:
                        start_next()
            assert error is not None
            raise error
        finally:
            for task in pending:
                task.cancel()
            await asyncio.gather(*pending, return_exceptions=True)

    async def stream(self, request: dict) -> AsyncIterator[LLMEvent]:
        body = to_openai(request, model=self.model, reasoning_effort=self._effort)
        text = ""
        calls: dict[int, dict] = {}
        finish = None
        try:
            response, lines, line = await self._first_stream(body)
        except _HTTPError as exc:
            raise RuntimeError(f"Gemini HTTP {exc.status}: {exc.detail}") from None
        # Gemini reports overload (503) as a JSON error body appended to a
        # 200 stream, after partial content. Skipping it would pass the cut-off
        # text on as a complete answer.
        stray: list[str] = []
        try:
            while True:
                if line.startswith("data:"):
                    data = line[5:].strip()
                    if data == "[DONE]":
                        break
                    choice = (json.loads(data).get("choices") or [{}])[0]
                    delta = choice.get("delta") or {}
                    if delta.get("content"):
                        text += delta["content"]
                        yield LLMEvent(kind="text", text=delta["content"])
                    for part in delta.get("tool_calls") or ():
                        call = calls.setdefault(
                            part.get("index", len(calls)), {"arguments": ""}
                        )
                        function = part.get("function") or {}
                        call["id"] = part.get("id") or call.get("id")
                        call["name"] = function.get("name") or call.get("name")
                        call["arguments"] += function.get("arguments") or ""
                        if part.get("extra_content"):
                            call["extra_content"] = part["extra_content"]
                    finish = choice.get("finish_reason") or finish
                elif line.strip():
                    stray.append(line)
                line = await anext(lines, None)
                if line is None:
                    break
        finally:
            await response.aclose()
        if stray:
            error = _stream_error(stray)
            raise RuntimeError(f"Gemini stream failed mid-answer: HTTP {error.status}: {error.detail}")

        tool_calls = tuple(
            ToolCall(
                id=call.get("id") or f"call_{index}",
                name=call["name"],
                input=json.loads(call["arguments"] or "{}"),
            )
            for index, call in sorted(calls.items())
        )
        content: list[dict] = [{"type": "text", "text": text}] if text else []
        for (_, call), tool in zip(sorted(calls.items()), tool_calls, strict=True):
            block = {"type": "tool_use", "id": tool.id, "name": tool.name, "input": tool.input}
            if call.get("extra_content"):
                block["extra_content"] = call["extra_content"]
            content.append(block)
        yield LLMEvent(
            kind="turn_end",
            tool_calls=tool_calls,
            stop_reason="tool_use" if tool_calls else ("max_tokens" if finish == "length" else "end_turn"),
            assistant_content=content,
        )
