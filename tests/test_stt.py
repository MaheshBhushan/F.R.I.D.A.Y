"""Tests for friday.voice.stt: fake-transport plumbing, the preroll seam, local
VAD independence from any transport, and the max-wait turn-close cap.

No network access and no live mic: the fake transport below is injected via a
constructor parameter (dependency injection), never imported by stt.py itself.
"""

from __future__ import annotations

import asyncio
import time
from collections.abc import AsyncIterator
from typing import Any

import pytest
from _helpers import sync

from friday.core.spans import start_turn
from friday.voice.stt import (
    DeepgramTransport,
    EndpointConfig,
    EndpointStats,
    FluxTransportPool,
    LocalVAD,
    SpeechSignal,
    TranscriptEvent,
    run_utterance,
)
from friday.voice.wake import CHUNK_SAMPLES, SAMPLE_RATE, TEST_WAV, WakeDetection, _iter_wav_chunks


class FakeTransport:
    """Mimics Deepgram's streaming message shapes: interim is_final=false results
    with growing transcripts, then a final. Captures every byte sent so the
    preroll/live seam can be asserted byte-exact."""

    def __init__(
        self, events: list[tuple[float, TranscriptEvent]], config: dict | None = None
    ) -> None:
        self._events = events
        self.config = config or {}
        self.sent_audio = bytearray()
        self.closed = False

    async def __aenter__(self) -> FakeTransport:
        return self

    async def __aexit__(self, *exc_info: Any) -> None:
        self.closed = True

    async def send_media(self, chunk: bytes) -> None:
        self.sent_audio.extend(chunk)

    async def send_close_stream(self) -> None:
        self.closed = True

    def __aiter__(self) -> AsyncIterator[TranscriptEvent]:
        return self._iter()

    async def _iter(self) -> AsyncIterator[TranscriptEvent]:
        for delay, event in self._events:
            if delay:
                await asyncio.sleep(delay)
            yield event


def _make_detection(
    live_chunks: list[bytes], preroll_chunks: int = 3, turn_id: str = "t", close: bool = True
) -> WakeDetection:
    preroll = b"".join(live_chunks[:preroll_chunks])
    rest = live_chunks[preroll_chunks:]
    live: asyncio.Queue[bytes | None] = asyncio.Queue()
    for c in rest:
        live.put_nowait(c)
    if close:
        live.put_nowait(None)
    return WakeDetection(
        model="test",
        score=1.0,
        timestamp=time.time(),
        turn_id=turn_id,
        preroll=preroll,
        preroll_samples=len(preroll) // 2,
        preroll_seconds=(len(preroll) // 2) / SAMPLE_RATE,
        live=live,
    )


def _silence_chunks(n: int) -> list[bytes]:
    return [b"\x00" * (CHUNK_SAMPLES * 2) for _ in range(n)]


@sync
async def test_interims_arrive_before_final(tmp_path):
    chunks = _iter_wav_chunks(TEST_WAV) + _silence_chunks(10)
    detection = _make_detection(chunks)
    events = [
        (0.0, TranscriptEvent(text="hey", is_final=False)),
        (0.01, TranscriptEvent(text="hey there", is_final=False)),
        (
            0.01,
            TranscriptEvent(text="hey there friday", is_final=True, speech_final=True),
        ),
    ]
    transport = FakeTransport(events)
    span = start_turn("reflex", turn_id=detection.turn_id, path=tmp_path / "spans.jsonl")

    seen = [event async for event in run_utterance(detection, transport, span=span)]

    interims = [e for e in seen if not e.is_final]
    finals = [e for e in seen if e.is_final]
    assert len(interims) >= 2
    assert len(finals) == 1
    last_interim_index = max(i for i, e in enumerate(seen) if not e.is_final)
    final_index = min(i for i, e in enumerate(seen) if e.is_final)
    assert last_interim_index < final_index
    assert "speech_ended_vad" in span.stages
    assert "stt_final" in span.stages
    assert span.stages["speech_ended_vad"] <= span.stages["stt_final"]


@sync
async def test_preroll_seam_byte_exact():
    chunks = _iter_wav_chunks(TEST_WAV) + _silence_chunks(10)
    detection = _make_detection(chunks, preroll_chunks=3)
    live_chunks_sent = chunks[3:]  # what _make_detection queued after the preroll
    expected = detection.preroll + b"".join(live_chunks_sent)

    events = [(0.0, TranscriptEvent(text="x", is_final=True, speech_final=True))]
    transport = FakeTransport(events)

    async for _ in run_utterance(detection, transport):
        pass

    assert expected.startswith(bytes(transport.sent_audio))
    assert transport.sent_audio[: len(detection.preroll)] == detection.preroll
    seam = len(detection.preroll)
    assert transport.sent_audio[seam : seam + len(live_chunks_sent[0])] == live_chunks_sent[0]


def test_flux_turn_info_maps_end_of_turn_to_final():
    from types import SimpleNamespace

    transport = DeepgramTransport.__new__(DeepgramTransport)
    transport._queue = asyncio.Queue()
    transport._on_message(SimpleNamespace(type="TurnInfo", event="EndOfTurn", transcript="hello"))
    event = transport._queue.get_nowait()
    assert event == TranscriptEvent(
        text="hello", is_final=True, speech_final=True, turn_event="EndOfTurn"
    )


def _nova_result(text: str, is_final: bool = False):
    from types import SimpleNamespace

    return SimpleNamespace(
        type="Results",
        is_final=is_final,
        speech_final=is_final,
        channel=SimpleNamespace(alternatives=[SimpleNamespace(transcript=text)]),
    )


def test_nova_segments_accumulate_into_one_final():
    """Nova finalizes a segment at each short pause; that must neither end the
    turn nor drop the words before or after the pause."""
    from types import SimpleNamespace

    transport = DeepgramTransport("key", model="nova-3")
    utterance_end = SimpleNamespace(type="UtteranceEnd")
    for message in (
        utterance_end,  # noise before any words must not end the turn
        _nova_result("Friday, open", is_final=True),
        _nova_result(""),
        _nova_result("the project"),
        _nova_result("the project and"),  # noise can keep the last segment interim
        utterance_end,
        SimpleNamespace(type="Metadata"),  # the flush must not repeat the turn
    ):
        transport._on_message(message)
    seen = [transport._queue.get_nowait() for _ in range(transport._queue.qsize())]
    assert [(e.text, e.is_final, e.speech_final) for e in seen] == [
        ("Friday, open", False, False),
        ("Friday, open the project", False, False),
        ("Friday, open the project and", False, False),
        ("Friday, open the project and", True, False),
    ]


def test_utterance_end_closes_a_turn_whose_pause_the_vad_never_heard():
    class DeafVAD:
        def feed(self, _chunk):
            return SpeechSignal.NONE

    async def scenario():
        detection = _make_detection(_silence_chunks(4))
        detection.live = asyncio.Queue()  # the microphone stays open
        transport = FakeTransport(
            [(0.0, TranscriptEvent("what time is it", is_final=True, utterance_end=True))]
        )
        return [e async for e in run_utterance(detection, transport, vad=DeafVAD())]

    seen = asyncio.run(asyncio.wait_for(scenario(), timeout=2))
    assert [e.text for e in seen] == ["what time is it"]


def test_close_stream_flushes_before_waiting_for_end_of_turn():
    class FlushTransport(FakeTransport):
        def __init__(self):
            super().__init__([])
            self.flushed = asyncio.Event()

        async def send_close_stream(self) -> None:
            self.flushed.set()

        async def _iter(self):
            await self.flushed.wait()
            yield TranscriptEvent("complete", is_final=True, speech_final=True)

    async def scenario():
        transport = FlushTransport()
        detection = _make_detection(_iter_wav_chunks(TEST_WAV) + _silence_chunks(10))
        return [event async for event in run_utterance(detection, transport)]

    assert asyncio.run(scenario())[-1].text == "complete"


def test_flux_pool_reuses_live_warm_socket_and_replenishes_it():
    opened = []

    class PooledFake:
        connected = True

        def __init__(self, *_args, **_kwargs):
            opened.append(self)

        async def __aenter__(self):
            return self

        async def __aexit__(self, *_exc):
            self.connected = False

        async def abort(self):
            self.connected = False

    async def scenario():
        pool = FluxTransportPool("key", transport_factory=PooledFake)
        pool.prewarm()
        await asyncio.sleep(0)
        async with pool() as transport:
            assert transport is opened[0]
        await asyncio.sleep(0)
        assert len(opened) == 2
        await pool.close()

    asyncio.run(scenario())


@sync
async def test_local_vad_fires_without_transport(tmp_path):
    chunks = _iter_wav_chunks(TEST_WAV) + _silence_chunks(10)
    detection = _make_detection(chunks)
    span = start_turn("reflex", turn_id=detection.turn_id, path=tmp_path / "spans.jsonl")

    events = [event async for event in run_utterance(detection, None, span=span)]

    assert events == []  # no transport => no transcript events, only local VAD
    assert "speech_ended_vad" in span.stages


# ---------------------------------------------------------------------------
# Adaptive fallback closes the turn if Flux never sends EndOfTurn.
# ---------------------------------------------------------------------------


@sync
async def test_max_wait_cap_closes_turn(tmp_path):
    chunks = _iter_wav_chunks(TEST_WAV) + _silence_chunks(10)
    detection = _make_detection(chunks, close=False)  # the mic stays open
    # Interims only, forever - transport never sends is_final/speech_final/utterance_end.
    events = [(0.05, TranscriptEvent(text="still talking", is_final=False)) for _ in range(50)]
    transport = FakeTransport(events)
    span = start_turn("reflex", turn_id=detection.turn_id, path=tmp_path / "spans.jsonl")

    config = EndpointConfig(vad_pause_ms=400, fast_ms=500, patient_ms=700, max_ms=800)
    stats = EndpointStats()
    async for _ in run_utterance(
        detection, transport, span=span, endpoint_config=config, endpoint_stats=stats
    ):
        pass

    assert "speech_ended_vad" in span.stages
    assert "stt_final" in span.stages
    endpoint_ms = (stats.finalized_at - stats.final_speech_at) * 1000
    assert 690 <= endpoint_ms <= 780


def test_segment_final_does_not_end_the_turn_before_speech_final():
    """An empty finalized wake segment must not cut off the following command."""

    async def scenario():
        chunks = _iter_wav_chunks(TEST_WAV) + _silence_chunks(10)
        detection = _make_detection(chunks)
        transport = FakeTransport(
            [
                (0.0, TranscriptEvent(text="", is_final=True)),
                (
                    0.05,
                    TranscriptEvent(text="are you working", is_final=True, speech_final=True),
                ),
            ]
        )
        return [event async for event in run_utterance(detection, transport)]

    seen = asyncio.run(scenario())
    assert [event.text for event in seen] == ["", "are you working"]


def test_missing_api_key_exits_nonzero(monkeypatch, capsys):
    from friday.voice.stt import _require_api_key

    monkeypatch.delenv("DEEPGRAM_API_KEY", raising=False)
    with pytest.raises(SystemExit) as exc_info:
        _require_api_key()
    assert exc_info.value.code != 0
    err = capsys.readouterr().err
    assert "DEEPGRAM_API_KEY" in err


def test_local_vad_class_detects_speech_and_silence():
    vad = LocalVAD()
    chunks = _iter_wav_chunks(TEST_WAV) + _silence_chunks(10)
    signals = [s for s in map(vad.feed, chunks) if s is not SpeechSignal.NONE]
    assert signals == [SpeechSignal.STARTED, SpeechSignal.PAUSE]


# --- regressions the fake transport could not expose (found against live Deepgram) ---


def test_zero_length_chunks_are_never_sent():
    """Deepgram reads an empty binary frame as end-of-stream and closes the
    socket, which presents as a mid-turn network failure. An empty preroll is a
    legitimate state (a turn opened with no buffered audio), so it must be
    skipped rather than forwarded.
    """

    async def scenario():
        # Neither the empty preroll nor the empty live chunk may reach the transport.
        chunks = [b"\x01\x02" * CHUNK_SAMPLES, b"", b"\x03\x04" * CHUNK_SAMPLES]
        detection = _make_detection(chunks, preroll_chunks=0)
        transport = FakeTransport([(0.0, TranscriptEvent(text="hi", is_final=True))])
        async for _ in run_utterance(detection, transport):
            pass
        return transport

    transport = asyncio.run(scenario())
    expected = (b"\x01\x02" * CHUNK_SAMPLES) + (b"\x03\x04" * CHUNK_SAMPLES)
    assert bytes(transport.sent_audio) == expected


def test_turn_closes_when_audio_ends_without_a_silence_tail():
    """Exhausted audio is itself a definitive speech-end: audio that stops with
    no trailing silence window must not leave the closer waiting forever.
    """

    async def scenario():
        # Continuous non-silent audio, then an immediate end: local VAD never
        # observes the trailing silence it needs to declare speech-end.
        detection = _make_detection([b"\x40\x10" * CHUNK_SAMPLES] * 4, preroll_chunks=0)
        with start_turn("reasoning") as span:
            async for _ in run_utterance(detection, None, span=span):
                pass
            return dict(span.stages)

    stages = asyncio.run(asyncio.wait_for(scenario(), timeout=5.0))
    assert "speech_ended_vad" in stages
    assert "stt_final" in stages


def test_pump_failure_surfaces_instead_of_an_empty_turn():
    """A dead audio pump must raise, not degrade into a silent empty turn."""

    class ExplodingTransport(FakeTransport):
        async def send_media(self, chunk: bytes) -> None:
            raise RuntimeError("socket is gone")

    async def scenario():
        detection = _make_detection([b"\x01\x02" * CHUNK_SAMPLES], preroll_chunks=0)
        transport = ExplodingTransport([])
        async for _ in run_utterance(detection, transport):
            pass

    with pytest.raises(RuntimeError, match="socket is gone"):
        asyncio.run(scenario())
