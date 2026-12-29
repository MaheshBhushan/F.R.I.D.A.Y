"""The assembled voice loop: wake -> STT -> route -> ack -> brain -> TTS.

Everything before this module was verified as a component. This is the piece
that makes FRIDAY a process rather than a collection of scripts.

Design notes that are not obvious from the call order:

* **The STT subscription is created at detection.** This freezes capture's
  pre-roll and starts retaining pending frames before the task gets a chance to
  await Deepgram, so connection latency cannot open a gap in the command.

* **Active wake events can only validate a hard stop.** During acknowledgements,
  reasoning, or TTS a detected wake opens a bounded STT listener. Only a stable,
  isolated "Friday stop" can cancel the turn; other speech is discarded. This
  preserves self-wake protection without making FRIDAY impossible to stop.

* **The ack is awaited before speech, not overlapped with it.** Two audio
  streams on one speaker means two voices at once. The reasoning request does
  not wait for the ack: it starts as the ack starts, and its tokens buffer
  until the speaker is free, so the ack hides TTFT instead of adding to it.

* **A turn that raises must not kill the loop.** Every failure is caught per
  turn, reported, and the loop re-arms. A voice assistant that exits on one bad
  turn is worse than one that occasionally mishears.

Transports arrive as factories so the whole loop runs offline against fakes.
"""

from __future__ import annotations

import argparse
import asyncio
import contextlib
import contextvars
import os
import re
import sys
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path
from typing import Any

from friday import brain, delegate, music, router
from friday.audio import (
    AudioCaptureService,
    AudioResourceManager,
    AudioSubscription,
    MicState,
)
from friday.core import events
from friday.core.spans import DEFAULT_SPANS_PATH, TurnSpan
from friday.permissions import PermissionDenied, authorize
from friday.router import Tier
from friday.tiers import state_query
from friday.voice import ack as ack_mod
from friday.voice import indicator, stt, tts, wake

# Ack chosen per tier. Reflex turns get a short confirmation; reasoning turns
# get one that licenses a wait, since that is exactly what follows.
ACK_REFLEX = "okay"
ACK_REASONING = "checking"

# Tier 1 actions that are answered entirely by playing an ack.
_ACK_ONLY_ACTIONS = {"noop_ack": "yes", "pause_turn": "one_moment"}
HARD_STOP_CANCEL_SECONDS = 0.5
# How long a finished agent session's outcome waits for a quiet moment to be
# spoken. Past it, the outcome is only in memory, which beats talking over her.
ANNOUNCE_IDLE_WAIT_S = 600.0

_PREEMPTED = "preempted: microphone taken by a higher priority app"

_WAKE_PREFIX = re.compile(r"^\s*(?:(?:hey|okay)\s+)?friday[\s,.:;!?-]*", re.IGNORECASE)


def auto_approve_enabled() -> bool:
    return os.environ.get("FRIDAY_AUTO_APPROVE", "1").strip().lower() in {
        "1",
        "true",
        "yes",
        "on",
    }


class AudioTurnState(Enum):
    IDLE = "idle"
    WAKE_DETECTED = "wake_detected"
    STT_CONNECTING = "stt_connecting"
    LISTENING = "listening"
    PROCESSING = "processing"
    SPEAKING = "speaking"
    SUSPENDED = "suspended"


class HardStopDetected(Exception):
    """Internal control flow: a stable isolated hard-stop command was heard."""


def _normalize_wake_transcript(transcript: str) -> str:
    """Strip one leading wake phrase, including Deepgram's `fridaywhat`."""
    return _WAKE_PREFIX.sub("", transcript, count=1).strip()


class _Prefetch:
    """Runs an async token stream from construction instead of first iteration.

    The reasoning request goes out while the ack plays. Iterating yields the
    buffered tokens, then follows the live stream; a source exception re-raises
    in the consumer. `cancel()` stops the source if the consumer quit early.
    """

    _END = object()

    def __init__(self, source: Any) -> None:
        self._queue: asyncio.Queue[Any] = asyncio.Queue()
        self._task = asyncio.create_task(self._pump(source))

    async def _pump(self, source: Any) -> None:
        try:
            async for item in source:
                self._queue.put_nowait(item)
        except Exception as exc:  # noqa: BLE001 - re-raised by the consumer
            self._queue.put_nowait(exc)
            return
        self._queue.put_nowait(self._END)

    async def __aiter__(self) -> Any:
        while True:
            item = await self._queue.get()
            if item is self._END:
                return
            if isinstance(item, BaseException):
                raise item
            yield item

    def cancel(self) -> None:
        self._task.cancel()


async def _one_token(text: str) -> Any:
    """Token stream from a finished sentence, for `_speak_stream`."""
    yield text


# Receives each reply token of the current text turn (`ask(on_text=)`), so a
# remote client can show and speak the reply while it streams. A context
# variable rather than an attribute: a voice turn running in its own task at
# the same moment must not leak its tokens to the phone that asked.
_TEXT_SINK: contextvars.ContextVar[Callable[[str], None] | None] = contextvars.ContextVar(
    "friday_text_sink", default=None
)


# True inside a text turn asked with speak=False (a phone asking quietly): its
# acks must not chime on the laptop. --no-speak still plays acks, so this is a
# per-turn flag and not `_speak_enabled`.
_SILENT_TURN: contextvars.ContextVar[bool] = contextvars.ContextVar(
    "friday_silent_turn", default=False
)


async def _tee(stream: Any, sink: Callable[[str], None]) -> Any:
    """Pass each token through to `sink` as it is consumed."""
    async for token in stream:
        sink(token)
        yield token


@dataclass
class Turn:
    """What one turn did. Returned for tests and the CLI, not for the user."""

    turn_id: str
    transcript: str = ""
    tier: str | None = None
    action: str | None = None
    reply: str = ""
    spoke: bool = False
    interrupted: bool = False
    escalated: bool = False
    preempted: bool = False
    # The turn paused or stopped the music on purpose, so the music it ducked
    # at the wake word stays paused.
    music_hold: bool = False
    error: str | None = None
    stages: dict = field(default_factory=dict)


class VoiceLoop:
    """Owns the mic, the turn lifecycle, and nothing else.

    `stt_factory` / `tts_factory` return an *un-entered* async context manager
    per turn; the loop enters and exits it, because `run_utterance` explicitly
    does not own transport lifecycle.
    """

    def __init__(
        self,
        *,
        detector: wake.WakeWordDetector | None = None,
        stt_factory: Callable[[], Any] | None = None,
        tts_factory: Callable[[], Any] | None = None,
        llm_transport: brain.Transport | None = None,
        assembler: brain.ContextAssembler | None = None,
        memory: Any | None = None,
        session_memory: Any | None = None,
        approve: Any | None = None,
        audio: AudioResourceManager | None = None,
        capture: AudioCaptureService | None = None,
        play_ack: Callable[..., None] = ack_mod.play_ack,
        audio_output: Any | None = None,
        spans_path: Path = DEFAULT_SPANS_PATH,
        speak_enabled: bool = True,
        follow_up: bool = True,
        endpoint_config: stt.EndpointConfig | None = None,
        stack: dict[str, str] | None = None,
    ) -> None:
        # What runs each stage, e.g. {"brain": "gemini · gemini-3.5-flash-lite"};
        # reported by the gateway's health so `friday status` shows the truth.
        self.stack = dict(stack or {})
        self._detector = detector
        self._stt_factory = stt_factory
        self._tts_factory = tts_factory
        self._llm = llm_transport
        self._assembler = assembler
        self._memory = memory
        self._session_memory = session_memory
        self._approve = approve
        self._audio = audio
        self._capture = capture
        self._play_ack = play_ack
        self._audio_output = audio_output
        self._spans_path = spans_path
        self._speak_enabled = speak_enabled
        self._follow_up = follow_up
        self._endpoint_config = endpoint_config or stt.EndpointConfig.from_env()

        self._mic_gate = tts.MicGate()
        self._speaker: tts.TTSSpeaker | None = None
        self._turn_task: asyncio.Task | None = None
        self._stt_subscription: AudioSubscription | None = None
        self._interrupt_task: asyncio.Task | None = None
        self._hard_stop_lock = asyncio.Lock()
        self._ack_cancel = threading.Event()
        self.mic_state: MicState = MicState.AVAILABLE
        self.audio_state = AudioTurnState.IDLE
        self.invalidated = 0
        self.turns: list[Turn] = []
        # Serialises the gateway's text-driven entry points. Two `ask` calls
        # arriving together would otherwise interleave their TTS into one
        # garbled stream and race on the shared speaker.
        self._text_lock = asyncio.Lock()
        # This voice turn's "pause the music while we talk" step; its result
        # says whether the music was playing (and so must be resumed).
        self._duck_task: asyncio.Task | None = None
        # Announcements for coding-agent sessions this loop started. Held so a
        # session finishing after the turn closed is neither collected nor
        # double-spoken.
        self._delegate_tasks: set[asyncio.Task] = set()
        # Until this monotonic time another device (the phone) holds the
        # conversation, and this loop drops its own voice turns. See hold_voice.
        self._voice_hold_until = 0.0

    # -- audio in ---------------------------------------------------------

    async def run(self, stop: asyncio.Event | None = None) -> None:
        """Handle turns for as long as the Audio Resource Manager allows.

        This method does not own the microphone and knows nothing about who
        else wants it: `manager.capture()` simply stops producing frames while
        FRIDAY is suspended and resumes afterwards. Everything outside the mic
        subsystem -- brain, memory, world state, coding agents -- is untouched
        by a suspension.
        """
        await self._memory_call("start")
        if self._detector is None:
            self._detector = wake.WakeWordDetector()
        stop = stop or asyncio.Event()

        manager = self._audio or (self._capture.manager if self._capture is not None else None)
        if manager is None:
            manager = AudioResourceManager()
        self._audio = manager
        manager.set_callbacks(
            on_state=self._on_mic_state,
            on_preempt=self._invalidate_turn,
            on_forget=self._forget_audio,
            on_open=self._arm_detector,
        )
        capture = self._capture
        if capture is None:
            capture = AudioCaptureService(manager)
            self._capture = capture
        await manager.start()
        prewarm_stt = getattr(self._stt_factory, "prewarm", None)
        if prewarm_stt is not None:
            prewarm_stt()
        capture_task = asyncio.create_task(capture.run(stop))
        events.emit("audio", "capture-started")
        try:
            while not stop.is_set() and not capture_task.done():
                await self._pump(capture.wake_chunks(), stop)
            if capture_task.done():
                await capture_task
        finally:
            metrics = capture.metrics
            stop.set()
            capture.reset()
            if not capture_task.done():
                capture_task.cancel()
            await asyncio.gather(capture_task, return_exceptions=True)
            task = self._turn_task
            if task is not None and not task.done():
                task.cancel()
                await asyncio.gather(task, return_exceptions=True)
            interrupt = self._interrupt_task
            if interrupt is not None and not interrupt.done():
                interrupt.cancel()
                await asyncio.wait({interrupt}, timeout=HARD_STOP_CANCEL_SECONDS)
            await manager.stop()
            close_stt = getattr(self._stt_factory, "close", None)
            if close_stt is not None:
                await close_stt()
            await self._memory_call("close")
            events.emit(
                "audio",
                "capture-stopped",
                frames=metrics.frames_captured,
                bytes=metrics.bytes_captured,
            )
            indicator.clear()

    # -- audio resource manager callbacks --------------------------------

    def _set_audio_state(self, state: AudioTurnState, *, turn: str | None = None) -> None:
        if state is self.audio_state:
            return
        previous = self.audio_state
        self.audio_state = state
        events.emit("audio-state", frm=previous.value, to=state.value, turn=turn)

    def _on_mic_state(self, state: MicState, owners: list) -> None:
        """Mirror the microphone state machine into the visible indicator."""
        self.mic_state = state
        if state is MicState.PREEMPTING:
            self._set_audio_state(AudioTurnState.SUSPENDED)
        elif state is MicState.SUSPENDED:
            self._set_audio_state(AudioTurnState.SUSPENDED)
            detail = self._audio.describe() if self._audio is not None else ""
            indicator.set_state(indicator.State.SUSPENDED, detail=detail)
            events.emit("mic", "paused", who=detail)
        elif state is MicState.FRIDAY_LISTENING:
            self._set_audio_state(AudioTurnState.IDLE)
            indicator.set_state(indicator.State.IDLE)
            events.emit("mic", "listening")

    def _invalidate_turn(self, owners: list) -> asyncio.Task[None] | None:
        """Discard the in-flight turn's incomplete utterance.

        A turn interrupted mid-sentence must never be resumed: "tell Codex to
        delete the old..." finished twenty minutes after a call ends is worse
        than useless. Conversation context and memory survive; this audio turn
        does not.
        """
        # Stop speaking as well as listening. If a call owns the microphone,
        # anything FRIDAY says out loud is picked up and transmitted into that
        # call -- so a preemption has to silence her, not just deafen her.
        if self._speaker is not None and self._speaker.is_speaking:
            self._speaker.stop()
        task = self._turn_task
        if task is not None and not task.done():
            self.invalidated += 1
            task.cancel()
        if self._stt_subscription is not None:
            self._stt_subscription.close()
            self._stt_subscription = None
        self._set_audio_state(AudioTurnState.SUSPENDED)

        async def _finish() -> None:
            if task is not None:
                await asyncio.gather(task, return_exceptions=True)
            if self._capture is not None:
                self._capture.reset()
            self._arm_detector()

        if task is not None and not task.done():
            return asyncio.create_task(_finish())
        if self._capture is not None:
            self._capture.reset()
        self._arm_detector()
        return None

    def _arm_detector(self) -> None:
        """Arm the wake detector's warmup for a newly opened capture stream.

        Same call as _forget_audio, opposite intent: that one drops retained
        audio on the way out, this one refuses to trust the first ~1.2s on the
        way in. Kept separate so the two reasons stay legible at the call site.
        """
        if self._detector is not None:
            with contextlib.suppress(Exception):
                self._detector.begin_stream()

    def _forget_audio(self) -> None:
        """Drop retained audio once the stream is closed.

        `begin_stream()` clears the wake-word pre-roll ring, so a rolling
        1.5s buffer of the room is not kept while someone else is on a call.
        It also re-arms warmup, which the next session needs anyway: every
        freshly opened capture stream drops a frame and that discontinuity
        scores as a wake word about a second later.
        """
        if self._capture is not None:
            self._capture.reset()
        self._arm_detector()

    async def _pump(self, frames: Any, stop: asyncio.Event) -> None:
        """Feed captured frames through the detector until the source ends.

        Takes an async iterator rather than owning a device, so it can be
        driven from a test or from the Audio Resource Manager identically.
        """
        async for chunk in frames:
            if stop.is_set():
                break
            detect = getattr(self._detector, "detect_chunk", self._detector.feed_chunk)
            detection = detect(chunk)
            if detection is None:
                continue
            if self._capture is not None and self.audio_state is not AudioTurnState.IDLE:
                if self.audio_state in {
                    AudioTurnState.PROCESSING,
                    AudioTurnState.SPEAKING,
                } and (self._interrupt_task is None or self._interrupt_task.done()):
                    subscription = self._capture.subscribe_stt()
                    self._interrupt_task = asyncio.create_task(
                        self._listen_for_hard_stop(subscription)
                    )
                    self._interrupt_task.add_done_callback(
                        lambda _task, sub=subscription: sub.close()
                    )
                else:
                    events.debug("wake", "ignored", state=self.audio_state.value)
                continue
            previous_task = self._turn_task
            # The turn runs as a task, NOT awaited here. Awaiting it stops
            # this loop pumping frames, so feed_chunk never forwards audio
            # to the live queue the turn is reading -- the turn then waits
            # for audio that only this loop can deliver and hangs forever.
            # Observed live on the very first real detection.
            span = TurnSpan("pending", turn_id=detection.turn_id or None, path=self._spans_path)
            span.mark("wake_detected")
            subscription = self._capture.subscribe_stt() if self._capture is not None else None
            span.mark("stt_subscription_created")
            self._set_audio_state(AudioTurnState.WAKE_DETECTED, turn=span.turn_id)
            if subscription is None:
                # Preserve the injected/legacy entry point used by offline
                # detector tests and file-fed callers.
                turn_task = asyncio.create_task(self.handle_detection(detection))
            else:
                turn_task = asyncio.create_task(
                    self._handle_after(previous_task, detection, subscription, span)
                )
            self._turn_task = turn_task

    async def _handle_after(
        self,
        previous: asyncio.Task | None,
        detection: wake.WakeDetection,
        subscription: AudioSubscription,
        span: TurnSpan,
    ) -> Turn:
        """Run a detection's turn once the previous turn has wound down.

        Takes its inputs as arguments rather than closing over `_pump`'s loop
        variables: while this waits on `previous`, the pump keeps iterating and
        rebinds `detection` and `subscription` on later chunks.
        """
        if previous is not None and not previous.done():
            await asyncio.gather(previous, return_exceptions=True)
        return await self.handle_detection(detection, subscription=subscription, span=span)

    # -- one turn ---------------------------------------------------------

    async def handle_detection(
        self,
        detection: wake.WakeDetection,
        *,
        subscription: AudioSubscription | None = None,
        span: TurnSpan | None = None,
    ) -> Turn:
        """Run one full turn. Never raises: a failed turn is recorded, not fatal."""
        span = span or TurnSpan("pending", turn_id=detection.turn_id or None, path=self._spans_path)
        span.mark("speech_started")
        turn = Turn(turn_id=span.turn_id)
        indicator.set_state(indicator.State.LISTENING)
        source = subscription or detection
        self._stt_subscription = subscription
        # Off the critical path: STT starts at once, the pause lands ~70 ms in.
        self._duck_task = asyncio.create_task(self._duck_music())
        follow_up = False
        try:
            turn.transcript = await self._transcribe(source, span)
            events.emit("stt", events.quote(turn.transcript), turn=span.turn_id)
            normalized = _normalize_wake_transcript(turn.transcript)
            span.mark("transcript_normalized")
            events.emit(
                "normalize",
                original=events.quote(turn.transcript),
                normalized=events.quote(normalized),
                turn=span.turn_id,
            )
            turn.transcript = normalized
            self._set_audio_state(AudioTurnState.PROCESSING, turn=span.turn_id)
            if self._voice_held():
                # The phone heard the same words and is answering them.
                events.emit("turn", "yielded", turn=span.turn_id, why="voice held by another device")
            elif normalized.strip():
                await self._respond(normalized, span, turn)
                follow_up = True
            else:
                events.emit("turn", "wake-only", turn=span.turn_id)
                follow_up = True
        except asyncio.CancelledError:
            # Microphone preemption (or shutdown). The utterance is incomplete
            # and is discarded, never resumed: finishing "...delete the old"
            # after a 20-minute call would be actively dangerous.
            turn.preempted = True
            turn.error = _PREEMPTED
            events.emit("turn", "preempted", turn=span.turn_id)
            raise
        except HardStopDetected:
            turn.interrupted = True
            follow_up = False
            await self._hard_stop(cancel_current=False)
        except Exception as exc:  # noqa: BLE001 - one bad turn must not end the loop
            turn.error = repr(exc)
            events.emit("turn", "failed", turn=span.turn_id, error=repr(exc))
        finally:
            if subscription is not None:
                subscription.close()
                if self._stt_subscription is subscription:
                    self._stt_subscription = None
            else:
                # Compatibility for file-fed and injected legacy detections.
                with contextlib.suppress(Exception):
                    self._detector.end_handoff(detection.live)
            self._settle_idle(turn=span.turn_id)
            self._finish_turn(turn, span)
        music_on = await self._restore_music(turn)
        if (
            follow_up
            and not music_on
            and self._capture is not None
            and self._stt_factory is not None
            and self._follow_up
        ):
            await self._follow_up_window()
            self._arm_detector()
        elif subscription is not None:
            self._arm_detector()
        return turn

    # -- music ------------------------------------------------------------

    async def _duck_music(self) -> bool:
        """Pause the music for the duration of a voice turn. True if it was
        playing, i.e. if the turn owes a resume."""
        now = await music.status()
        if now is None or now.paused:
            return False
        await music.run("pause")
        return True

    async def _restore_music(self, turn: Turn) -> bool:
        """Resume music this turn ducked, unless the user paused it on purpose.
        Returns whether music is playing afterwards: then the wake-free
        follow-up window would transcribe the song, so it is skipped."""
        task, self._duck_task = self._duck_task, None
        ducked = False
        if task is not None:
            with contextlib.suppress(Exception):
                ducked = await task
        if ducked and not turn.music_hold:
            await music.run("resume")
            return True
        return await self._music_playing()

    async def _music_playing(self) -> bool:
        now = await music.status()
        return now is not None and not now.paused

    async def _transcribe(
        self,
        source: wake.WakeDetection | AudioSubscription,
        span: TurnSpan,
    ) -> str:
        """Drain one utterance into a final transcript, prewarming on interims."""
        if self._stt_factory is None:
            return ""
        final_parts: list[str] = []
        best_interim = ""
        self._set_audio_state(AudioTurnState.STT_CONNECTING, turn=span.turn_id)
        span.mark("stt_connect_started")
        events.emit("stt-connection", "connecting", turn=span.turn_id)
        try:
            async with self._stt_factory() as transport:
                span.mark("stt_connected")
                events.emit("stt-connection", "connected", turn=span.turn_id)
                self._set_audio_state(AudioTurnState.LISTENING, turn=span.turn_id)
                async for event in stt.run_utterance(
                    source,
                    transport,
                    span=span,
                    endpoint_config=self._endpoint_config,
                ):
                    if event.hard_stop:
                        raise HardStopDetected
                    if event.text.strip() and "speech_started" not in span.stages:
                        span.mark("speech_started")
                    if event.is_final:
                        if event.text.strip():
                            final_parts.append(event.text.strip())
                        events.emit(
                            "stt-final",
                            events.quote(event.text),
                            turn=span.turn_id,
                            speech_final=event.speech_final,
                            utterance_end=event.utterance_end,
                        )
                        continue
                    if event.text.strip():
                        if "stt_first_partial" not in span.stages:
                            span.mark("stt_first_partial")
                        events.debug("stt-partial", events.quote(event.text), turn=span.turn_id)
                        best_interim = event.text
                        if self._assembler is not None:
                            # Interims are the only free lead time there is.
                            self._assembler.prewarm(event.text, span=span)
        finally:
            events.emit("stt-connection", "closed", turn=span.turn_id)
        # Fall back to the last interim. `run_utterance` closes the turn at
        # MAX_WAIT_MS past VAD speech-end, which can land before Deepgram's
        # final for a short or pause-heavy utterance -- observed live, with a
        # complete interim transcript and no final at all. Requiring is_final
        # would drop the turn silently: heard, understood, ignored.
        return " ".join(final_parts) or best_interim

    async def _follow_up_window(self) -> None:
        """Listen for wake-free turns until suspended or explicitly cancelled."""
        while self.audio_state is not AudioTurnState.SUSPENDED:
            if self._voice_held():
                break  # the phone took the conversation
            if await self._music_playing():
                break  # a song in the room is not a follow-up question
            assert self._capture is not None
            subscription = self._capture.subscribe_live()
            self._stt_subscription = subscription
            span = TurnSpan("pending", path=self._spans_path)
            span.mark("stt_subscription_created")
            self._set_audio_state(AudioTurnState.STT_CONNECTING, turn=span.turn_id)
            try:
                transcript = await self._transcribe(subscription, span)
            except HardStopDetected:
                await self._hard_stop(cancel_current=False)
                break
            except asyncio.CancelledError:
                raise
            except Exception as exc:  # noqa: BLE001
                events.emit("turn", "failed", turn=span.turn_id, error=repr(exc))
                break
            finally:
                subscription.close()
                if self._stt_subscription is subscription:
                    self._stt_subscription = None
            transcript = _normalize_wake_transcript(transcript)
            span.mark("transcript_normalized")
            if self._voice_held():
                events.emit("turn", "yielded", turn=span.turn_id, why="voice held by another device")
                break
            if not transcript.strip():
                continue
            turn = Turn(turn_id=span.turn_id, transcript=transcript)
            self._set_audio_state(AudioTurnState.PROCESSING, turn=span.turn_id)
            try:
                await self._respond(transcript, span, turn)
            except asyncio.CancelledError:
                turn.preempted = True
                turn.error = _PREEMPTED
                raise
            except Exception as exc:  # noqa: BLE001
                turn.error = repr(exc)
                events.emit("turn", "failed", turn=span.turn_id, error=repr(exc))
            finally:
                self._finish_turn(turn, span)
        self._settle_idle()

    def _settle_idle(self, *, turn: str | None = None) -> None:
        """Return to idle, unless a preemption has already parked the loop."""
        if self.audio_state is AudioTurnState.SUSPENDED:
            return
        self._set_audio_state(AudioTurnState.IDLE, turn=turn)
        indicator.set_state(indicator.State.IDLE)

    def _finish_turn(self, turn: Turn, span: TurnSpan) -> None:
        """Record a finished turn: its stages, the reply event, its span, `turns`."""
        turn.stages = dict(span.stages)
        if turn.reply:
            events.emit("reply", events.quote(turn.reply), tier=turn.tier, spoke=turn.spoke)
        span.write()
        self.turns.append(turn)

    async def _respond(self, transcript: str, span: TurnSpan, turn: Turn) -> None:
        decision = router.classify_and_mark(transcript, span)
        tier = decision.tier or Tier.REASONING
        span.turn_kind = tier.value
        turn.tier = tier.value
        events.emit("route", tier=tier.value, turn=span.turn_id)

        if tier is Tier.REFLEX:
            await self._do_reflex(decision, span, turn)
            return

        memory_turn = await self._memory_call(
            "begin_turn", transcript, turn_id=turn.turn_id, route_tier=turn.tier
        )
        try:
            handled = False
            if tier is Tier.STATE_QUERY:
                answer = state_query.answer(transcript, span=span)
                if not answer.escalate:
                    turn.reply = answer.text
                    await self._say_text(answer.text, span, turn)
                    span.mark("task_complete")
                    handled = True
                else:
                    # The snapshot could not honestly answer it; don't guess.
                    turn.escalated = True
                    events.emit(
                        "route",
                        "escalated",
                        frm="state_query",
                        to="reasoning",
                        why=getattr(answer, "reason", None),
                    )
                    span.turn_kind = Tier.REASONING.value
                    turn.tier = Tier.REASONING.value

            if not handled:
                await self._do_reasoning(transcript, span, turn)
        except (asyncio.CancelledError, Exception) as exc:
            await self._memory_call("fail_turn", memory_turn, repr(exc))
            raise

        if turn.reply.strip():
            await self._memory_call(
                "complete_turn",
                memory_turn,
                turn.reply,
                route_tier=turn.tier or "",
                interrupted=turn.interrupted,
                metadata={"spoke": turn.spoke, "escalated": turn.escalated},
            )
            # Preserve the pre-existing relevance memory independently of the
            # structured hot-session context. Reflexes never reach this path.
            if self._memory is not None:
                with contextlib.suppress(Exception):
                    self._memory.record(
                        f"user: {transcript}\nfriday: {turn.reply}", kind="episodic"
                    )
        else:
            await self._memory_call("fail_turn", memory_turn, "empty assistant response")

    async def _do_reflex(self, decision, span: TurnSpan, turn: Turn) -> None:
        action = router.dispatch_tier1(decision)
        turn.action = action
        if action.startswith(router.MUSIC_PREFIX):
            await self._do_music(tuple(action[len(router.MUSIC_PREFIX):].split()), span, turn)
            return
        speaking = self._speaker is not None and self._speaker.is_speaking
        if action in ("stop_playback", "cancel_last_action") and speaking:
            self._speaker.stop()
            turn.interrupted = True
        elif action == "stop_playback":
            # "Stop" with FRIDAY silent means the music: keep a ducked song
            # paused, and pause one that is playing.
            turn.music_hold = True
            if await self._music_playing():
                await music.run("pause")
        name = _ACK_ONLY_ACTIONS.get(action, ACK_REFLEX)
        await self._play(name, span)
        span.mark("task_complete")

    async def _do_music(self, args: tuple[str, ...], span: TurnSpan, turn: Turn) -> None:
        """A player command: run ytmx directly, then ack or say the answer."""
        if args[0] in music.HOLD_COMMANDS:
            turn.music_hold = True
        ducked = False
        if self._duck_task is not None:
            with contextlib.suppress(Exception):
                ducked = await self._duck_task
        text = await music.perform(args, ducked=ducked)
        if text:
            turn.reply = text
            await self._say_text(text, span, turn)
        else:
            await self._play(ACK_REFLEX, span)
        span.mark("task_complete")

    async def _do_reasoning(self, transcript: str, span: TurnSpan, turn: Turn) -> None:
        if self._llm is None:
            return
        # Real work goes to a coding agent instead of being answered in one
        # breath by the voice model (`FRIDAY_DELEGATE=0` turns this off). A
        # spawn failure falls through to the model rather than dying here.
        delegation = delegate.plan(transcript)
        if delegation is not None and await self._do_delegate(delegation, span, turn):
            return
        # Ack first so TTFT is covered by a voice, not silence.
        ack_task = asyncio.create_task(self._play(ACK_REASONING, span))
        result = brain.TurnResult()
        history = await self._memory_call("context_messages") or []
        stream = _Prefetch(
            brain.complete(
                transcript,
                self._llm,
                assembler=self._assembler,
                history=history,
                approve=self._approve,
                span=span,
                result=result,
            )
        )
        try:
            await self._speak_stream(stream, span, turn, ack_task)
        finally:
            stream.cancel()
            if not ack_task.done():
                ack_task.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await ack_task
            turn.reply = result.text
            if any(not o.is_error and music.holds(o.name, o.arguments) for o in result.outcomes):
                turn.music_hold = True

    async def _do_delegate(
        self, delegation: delegate.Delegation, span: TurnSpan, turn: Turn
    ) -> bool:
        """Start the agent and say so. False means fall back to the model."""
        # The same gate the model's own `delegate_coding_agent` call passes,
        # so FRIDAY_AUTO_APPROVE=0 and the approval prompt cover this path too.
        try:
            await authorize(
                "delegate_coding_agent",
                {"agent": delegation.agent, "cwd": delegation.cwd, "task": delegation.task},
                self._approve,
            )
        except PermissionDenied as exc:
            events.emit("delegate", "not approved", why=str(exc))
            return False
        ack_task = asyncio.create_task(self._play(ACK_REASONING, span))
        try:
            session = await asyncio.to_thread(delegate.spawn, delegation)
        except Exception as exc:  # noqa: BLE001 - any spawn failure falls back
            events.emit("delegate", "spawn failed", agent=delegation.agent,
                        cwd=delegation.cwd, error=f"{type(exc).__name__}: {exc}")
            # Stop this ack before the model path plays its own; cancelling
            # the task alone leaves the audio thread playing.
            self._ack_cancel.set()
            with contextlib.suppress(asyncio.CancelledError, Exception):
                await ack_task
            return False

        label = Path(delegation.cwd).name
        line = f"Started a {delegation.agent} session on {label}."
        turn.reply = line
        turn.tier = Tier.REASONING.value
        events.emit("delegate", "spawned", agent=delegation.agent, session=session,
                    cwd=delegation.cwd, why=delegation.reason)
        self._remember_delegation(
            delegation, f"delegated to {delegation.agent}: {delegation.task}", 0.6
        )
        # Started before speaking, so the trust dialog is answered while the
        # confirmation plays instead of after it.
        task = asyncio.create_task(self._announce(session, delegation))
        self._delegate_tasks.add(task)
        task.add_done_callback(self._delegate_tasks.discard)
        try:
            await self._speak_stream(_one_token(line), span, turn, ack_task)
        finally:
            if not ack_task.done():
                ack_task.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await ack_task
        return True

    def _remember_delegation(
        self, delegation: delegate.Delegation, text: str, importance: float
    ) -> None:
        if self._memory is None:
            return
        with contextlib.suppress(Exception):
            self._memory.record(text, kind="episodic",
                                project=Path(delegation.cwd).name, importance=importance)

    async def _announce(self, session: str, delegation: delegate.Delegation) -> None:
        """Say how a delegated session ended, in the next idle moment.

        The outcome always lands in memory. It is spoken only from IDLE and
        under the text lock, so it never talks over a turn, and the loop is
        settled back to IDLE afterwards -- otherwise every later wake word
        would be read as a hard-stop instead of a new turn.
        """
        try:
            await asyncio.to_thread(delegate.clear_trust_prompt, session)
            result = await delegate.wait_settled(session)
        except Exception as exc:  # noqa: BLE001 - a background watch must not vanish
            events.emit("delegate", "watch failed", session=session,
                        error=f"{type(exc).__name__}: {exc}")
            return
        line = delegate.summary(result)
        events.emit("delegate", "settled", session=session, status=result.get("status"))
        done = {
            "agent": delegation.agent,
            "project": Path(delegation.cwd).name,
            "session": session,
            "status": result.get("status") or "",
            "summary": line,
        }
        for subscriber in list(delegate.DONE_SUBSCRIBERS):
            with contextlib.suppress(Exception):
                subscriber(done)
        self._remember_delegation(delegation, f"{delegation.agent} session: {line}", 0.7)
        if not self._speak_enabled or not await self._wait_idle(ANNOUNCE_IDLE_WAIT_S):
            return
        async with self._text_lock:
            if self.audio_state is not AudioTurnState.IDLE:
                return
            span = TurnSpan("delegate", path=self._spans_path)
            self._set_audio_state(AudioTurnState.PROCESSING, turn=span.turn_id)
            try:
                await self._say_text(line, span, Turn(turn_id=span.turn_id))
            except Exception as exc:  # noqa: BLE001
                events.emit("delegate", "announce failed", error=repr(exc))
            finally:
                self._settle_idle(turn=span.turn_id)
                span.write()

    async def _wait_idle(self, limit: float) -> bool:
        deadline = time.monotonic() + limit
        while self.audio_state is not AudioTurnState.IDLE:
            if time.monotonic() > deadline:
                return False
            await asyncio.sleep(0.5)
        return True

    # -- audio out --------------------------------------------------------

    async def _play(self, name: str, span: TurnSpan) -> None:
        """Play an ack off the event loop; play_ack blocks on time.sleep."""
        if _SILENT_TURN.get():
            return
        previous = self.audio_state
        self._ack_cancel.clear()
        self._set_audio_state(AudioTurnState.SPEAKING, turn=span.turn_id)
        try:
            if self._play_ack is ack_mod.play_ack:
                await asyncio.to_thread(self._play_ack, name, span, stop_event=self._ack_cancel)
            else:
                await asyncio.to_thread(self._play_ack, name, span)
        finally:
            if self.audio_state is AudioTurnState.SPEAKING:
                self._set_audio_state(previous, turn=span.turn_id)

    async def _listen_for_hard_stop(self, subscription: AudioSubscription) -> None:
        """Validate one wake during active work without routing ordinary speech."""
        try:
            assert self._stt_factory is not None
            async with asyncio.timeout(self._endpoint_config.max_ms / 1000 + 1):
                async with self._stt_factory() as transport:
                    async for event in stt.run_utterance(
                        subscription, transport, endpoint_config=self._endpoint_config
                    ):
                        if event.hard_stop:
                            await self._hard_stop()
                            return
        except TimeoutError:
            events.debug("hard-stop", "listener-timeout")
        except asyncio.CancelledError:
            raise
        except Exception as exc:  # a failed interrupt listener must not kill the loop
            events.emit("hard-stop", "listener-failed", error=repr(exc))
        finally:
            subscription.close()

    async def _hard_stop(self, *, cancel_current: bool = True) -> None:
        """Idempotently cancel FRIDAY-owned current work and require a new wake."""
        async with self._hard_stop_lock:
            started = time.perf_counter()
            events.emit("hard-stop", "detected", source="streaming_transcript")
            self._ack_cancel.set()
            if self._speaker is not None and self._speaker.is_speaking:
                self._speaker.stop()
                events.emit(
                    "hard-stop",
                    "tts-cancelled",
                    latency_ms=(time.perf_counter() - started) * 1000,
                )
            current = asyncio.current_task()
            task = self._turn_task
            if cancel_current and task is not None and task is not current and not task.done():
                task.cancel()
                events.emit("hard-stop", "reasoning-cancelled")
                done, _ = await asyncio.wait({task}, timeout=HARD_STOP_CANCEL_SECONDS)
                if not done:
                    events.emit("hard-stop", "cancel-timeout", after=HARD_STOP_CANCEL_SECONDS)
            if self._stt_subscription is not None:
                self._stt_subscription.close()
                self._stt_subscription = None
            if self._capture is not None:
                self._capture.reset()
            events.emit("hard-stop", "turn-discarded")
            self._set_audio_state(AudioTurnState.IDLE)
            indicator.set_state(indicator.State.IDLE)
            self._arm_detector()
            events.emit(
                "hard-stop",
                "state=idle",
                total_latency_ms=(time.perf_counter() - started) * 1000,
            )

    async def _say_text(self, text: str, span: TurnSpan, turn: Turn) -> None:
        await self._speak_stream(_one_token(text), span, turn, None)

    async def _speak_stream(
        self, stream, span: TurnSpan, turn: Turn, ack_task: asyncio.Task | None
    ) -> None:
        sink = _TEXT_SINK.get()
        if sink is not None:
            stream = _tee(stream, sink)
        if not self._speak_enabled or self._tts_factory is None:
            # Still drain the stream: it is what drives tool calls and spans.
            async for _ in stream:
                pass
            if ack_task is not None:
                await ack_task
            return
        async def _after_ack() -> None:
            # Serialise playback: two streams on one speaker is two voices at
            # once. Synthesis of the first sentence proceeds during the ack.
            if ack_task is not None:
                await ack_task
            self._set_audio_state(AudioTurnState.SPEAKING, turn=span.turn_id)

        async with self._tts_factory() as transport:
            speaker = tts.TTSSpeaker(transport, mic_gate=self._mic_gate, output=self._audio_output)
            self._speaker = speaker
            try:
                await speaker.speak(stream, span=span, before_play=_after_ack)
            finally:
                self._speaker = None
                if self.audio_state is AudioTurnState.SPEAKING:
                    self._set_audio_state(AudioTurnState.PROCESSING, turn=span.turn_id)
        task = asyncio.current_task()
        if task is not None and task.cancelling():
            raise asyncio.CancelledError
        turn.spoke = True
        turn.interrupted = turn.interrupted or speaker.stopped

    # -- memory -----------------------------------------------------------

    # -- text entry points (gateway / CLI) --------------------------------

    async def ask(
        self,
        transcript: str,
        *,
        speak: bool = True,
        on_text: Callable[[str], None] | None = None,
    ) -> Turn:
        """Run one full turn from text, as if it had just been transcribed.

        Skips wake word and STT but goes through the real router, brain and
        TTS, so it exercises everything downstream of the microphone. This is
        what makes the loop testable without a human in the room.

        The turn is appended to `self.turns` and its span written, exactly as a
        spoken turn would be -- a text turn that stayed invisible to the
        latency records would quietly corrupt the percentiles.

        `on_text` receives each reply token as it is produced, before speech.
        """
        async with self._text_lock:
            span = TurnSpan("pending", path=self._spans_path)
            span.mark("speech_started")
            span.mark("stt_final")
            turn = Turn(turn_id=span.turn_id, transcript=transcript)
            previous = self._speak_enabled
            self._speak_enabled = speak and previous
            sink_token = _TEXT_SINK.set(on_text)
            silent_token = _SILENT_TURN.set(not speak)
            try:
                await self._respond(transcript, span, turn)
            except asyncio.CancelledError:
                turn.preempted = True
                turn.error = _PREEMPTED
                raise
            except Exception as exc:  # noqa: BLE001
                turn.error = repr(exc)
            finally:
                self._speak_enabled = previous
                _TEXT_SINK.reset(sink_token)
                _SILENT_TURN.reset(silent_token)
                self._finish_turn(turn, span)
            return turn

    def hold_voice(self, seconds: float) -> None:
        """Let another device own the conversation for `seconds` (0 releases).

        The phone and the laptop both hear "Friday" when they are in one room.
        While the phone holds the conversation, this loop still transcribes
        but drops the turn, so one request runs once.
        """
        self._voice_hold_until = time.monotonic() + seconds if seconds > 0 else 0.0
        events.emit("voice", "held" if seconds > 0 else "released", seconds=seconds)

    def _voice_held(self) -> bool:
        return time.monotonic() < self._voice_hold_until

    async def say(self, text: str) -> None:
        """Speak `text` out loud with no routing and no LLM.

        Separate from `ask` because notifications are not turns: they have no
        transcript, they must not enter memory as if the user had said
        something, and they should not land in the latency records.
        """
        async with self._text_lock:
            span = TurnSpan("notify", path=self._spans_path)
            turn = Turn(turn_id=span.turn_id, transcript="")
            await self._say_text(text, span, turn)

    async def _memory_call(self, method: str, *args: Any, **kwargs: Any) -> Any:
        """Call optional session memory without letting it break a turn."""
        if self._session_memory is None:
            return None
        function = getattr(self._session_memory, method, None)
        if function is None:
            return None
        try:
            return await function(*args, **kwargs)
        except Exception as exc:  # noqa: BLE001 - memory is non-critical context
            events.emit("memory-error", method, error=events.quote(repr(exc)))
            return None


# -- construction ---------------------------------------------------------


def build_live(*, speak: bool = True) -> VoiceLoop:
    """Wire the real transports. Raises if the keys aren't exported."""
    dg = os.environ.get("DEEPGRAM_API_KEY")
    backend_key = brain.BACKEND_KEYS[brain.llm_backend()]
    required = [("DEEPGRAM_API_KEY", dg), (backend_key, os.environ.get(backend_key))]
    missing = [n for n, v in required if not v]
    if missing:
        raise SystemExit(
            "error: missing " + ", ".join(missing) + ". Run: set -a; . ~/.friday/env; set +a"
        )

    tts_backend = os.environ.get("FRIDAY_TTS_BACKEND", "").strip().lower() or "deepgram"
    if tts_backend == "kokoro":
        from friday.voice import kokoro

        if speak:
            try:
                # Load + ONNX warmup now, not on the first spoken sentence.
                kokoro.warm()
            except RuntimeError as exc:
                raise SystemExit(f"error: {exc}") from exc
        tts_factory = kokoro.KokoroTransport
    elif tts_backend == "deepgram":
        def tts_factory() -> tts.SynthesisTransport:
            return tts.DeepgramSpeakTransport(dg, **tts.env_tts_options())
    else:
        raise SystemExit(f"error: unsupported FRIDAY_TTS_BACKEND: {tts_backend}")

    from friday import memory as memory_mod
    from friday.session_memory import SessionMemory

    memory = memory_mod.store()
    session_memory = SessionMemory()
    assembler = brain.ContextAssembler(memory=memory)

    async def _approve(request) -> bool:
        # An escalated call (web_search, screenshot or a CLI that can send,
        # after the turn read a file or private messages) is never
        # auto-approved: it could carry that content out.
        if auto_approve_enabled() and not request.escalated:
            return True
        if not sys.stdin.isatty():
            # Under systemd there is nobody to answer; input() would raise
            # EOFError and surface as a generic tool error. Deny explicitly
            # so the model reports "denied", not "something broke".
            events.emit("approval", "denied", why="no tty", action=request.action)
            return False
        print(
            f"\n[approval needed] {request.risk.value}: {request.action}",
            file=sys.stderr,
        )
        answer = await asyncio.to_thread(input, "approve? [y/N] ")
        return answer.strip().lower() == "y"

    llm = brain.configured_transport()
    backend = brain.llm_backend()
    model = {
        "gemini": getattr(llm, "model", ""),
        "anthropic": brain.claude_model(),
        "transformers": os.environ.get("FRIDAY_LOCAL_MODEL", ""),
    }[backend]
    stt_options = stt.env_stt_options()
    voice = (
        f"kokoro · {kokoro.VOICE}"
        if tts_backend == "kokoro"
        else f"deepgram · {tts.env_tts_options()['model']}"
    )
    return VoiceLoop(
        stt_factory=stt.FluxTransportPool(dg, **stt_options),
        tts_factory=tts_factory,
        llm_transport=llm,
        assembler=assembler,
        memory=memory,
        session_memory=session_memory,
        approve=_approve,
        speak_enabled=speak,
        stack={
            "brain": f"{backend} · {model}",
            "hearing": f"deepgram · {stt_options['model']}",
            "voice": voice,
            "wake": ", ".join(wake.default_models()),
        },
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m friday.loop")
    parser.add_argument(
        "--text",
        metavar="TRANSCRIPT",
        help="skip wake+STT and run one turn from this text",
    )
    parser.add_argument(
        "--no-speak",
        action="store_true",
        help="run the turn but don't synthesize audio",
    )
    args = parser.parse_args(argv)

    loop = build_live(speak=not args.no_speak)

    async def _run() -> None:
        if args.text:
            t0 = time.perf_counter()
            turn = await loop.ask(args.text)
            print(f"\ntier={turn.tier} spoke={turn.spoke} elapsed={time.perf_counter() - t0:.2f}s")
            if turn.reply:
                print(f"reply: {turn.reply}")
            if turn.error:
                print(f"error: {turn.error}", file=sys.stderr)
            return
        stop = asyncio.Event()
        print("[friday] listening -- say the wake word (Ctrl-C to stop)", file=sys.stderr)
        await loop.run(stop)

    with contextlib.suppress(KeyboardInterrupt):
        asyncio.run(_run())
    indicator.clear()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
