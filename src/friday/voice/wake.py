"""Local wake-word detection with a pre-roll ring buffer.

Runs a continuous mic capture loop, feeds 80ms PCM frames through
openWakeWord, and on detection hands the downstream speech pipeline a
stream that starts with the buffered pre-roll audio (so cloud STT socket
setup latency never clips the first word of the command) followed by
live audio with no gap and no duplicated samples.

Capture backend: sounddevice (installs cleanly via pip/uv on this
machine's PortAudio; pyaudio needs extra system dev headers to build).
Wake-word engine: openwakeword, pretrained "alexa" model, run through
the onnx inference framework (the tflite_runtime wheel in this venv is
built against numpy 1.x and segfaults/raises under numpy 2.x; onnx has
no such conflict and both runtimes ship in the package).
"""

from __future__ import annotations

import argparse
import asyncio
import os
import random
import time
import wave
from collections import deque
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from openwakeword.model import Model

from friday.core import events
from friday.core.spans import TurnSpan, start_turn

SAMPLE_RATE = 16000
CHUNK_SAMPLES = 1280  # 80ms @ 16kHz mono int16 - openWakeWord's native frame size
PREROLL_SECONDS = 1.5
PREROLL_CHUNKS = -(-int(PREROLL_SECONDS * SAMPLE_RATE) // CHUNK_SAMPLES)  # ceil
DEFAULT_THRESHOLD = 0.5
# Chunks to buffer without running inference after the detector starts.
# A freshly opened capture stream drops its second frame (measured: chunk 1
# came back at rms 4.7 between neighbours at 302 and 362), and openWakeWord's
# feature window is about a second wide, so that discontinuity reliably scores
# as a wake word 0.72-1.12s later -- a phantom turn on every startup, every
# time. 15 chunks (1.2s) clears the window before the first prediction.
WARMUP_CHUNKS = 15

# Only two pretrained models ship with openwakeword: "alexa" and "hey_jarvis".
# There is no "friday" model, so saying her name does nothing -- the single most
# confusing property of this system, and worth an env var rather than a code
# edit to change. FRIDAY_WAKE_MODEL takes a comma-separated list; every name
# must be one openwakeword can resolve, or Model() raises at construction.
_MODEL_ENV = "FRIDAY_WAKE_MODEL"

# Two false-accept filters, both from openWakeWord's own recommendations
# (README, "Noise Suppression and Voice Activity Detection" and "Threshold
# Scores"): run the bundled Silero VAD as a gate so a prediction only counts
# while speech is present, and require the prediction to hold for consecutive
# frames so one noisy frame cannot open a turn. Both are env-tunable because
# the right values depend on the room, and both log at wake-init so a report of
# "it fires at the TV" or "it ignores me" has a number to look at.
_VAD_ENV = "FRIDAY_WAKE_VAD"        # 0 disables the gate
_HITS_ENV = "FRIDAY_WAKE_HITS"      # consecutive frames above threshold
_SPEEX_ENV = "FRIDAY_WAKE_SPEEX"    # 1 forces on, 0 forces off
# `0.45` for every model, or `friday=0.45,hey_friday=0.7`: models trained to
# different quality need different cut-offs. `friday tune-wake` writes it.
THRESHOLD_ENV = "FRIDAY_WAKE_THRESHOLD"
DEFAULT_VAD = 0.5
DEFAULT_MIN_HITS = 2


def thresholds_from_env(fallback: float = 0.5) -> tuple[float, dict[str, float]]:
    """(default, per-model) thresholds from FRIDAY_WAKE_THRESHOLD.

    A bare number sets the default; `name=value` sets one model. Values are
    clamped to (0, 1) and anything unparseable is skipped, as with the other
    wake variables.
    """
    default, per_model = fallback, {}
    for item in os.environ.get(THRESHOLD_ENV, "").split(","):
        name, sep, raw = item.rpartition("=")
        try:
            value = max(0.01, min(0.99, float(raw)))
        except ValueError:
            continue
        if sep:
            per_model[name.strip()] = value
        else:
            default = value
    return default, per_model


def _env_float(name: str, fallback: float, *, low: float, high: float) -> float:
    raw = os.environ.get(name, "").strip()
    try:
        value = float(raw) if raw else fallback
    except ValueError:
        return fallback
    return max(low, min(high, value))


def _env_int(name: str, fallback: int, *, low: int) -> int:
    raw = os.environ.get(name, "").strip()
    try:
        return max(low, int(raw)) if raw else fallback
    except ValueError:
        return fallback


def _model_options(vad_threshold: float | None, speex: bool | None) -> dict:
    """Model() kwargs for the two false-accept filters.

    VAD is on by default. Speex noise suppression needs the `speexdsp_ns`
    wheel and stays off unless it imports *or* the user forces it: forcing it
    without the wheel should fail loudly at construction rather than quietly
    turning itself off.
    """
    options: dict[str, float | bool] = {}
    vad = (
        _env_float(_VAD_ENV, DEFAULT_VAD, low=0.0, high=1.0)
        if vad_threshold is None
        else vad_threshold
    )
    if vad > 0:
        options["vad_threshold"] = vad
    if speex is None:
        forced = os.environ.get(_SPEEX_ENV, "").strip()
        speex = forced == "1" if forced in ("0", "1") else _speex_available()
    if speex:
        options["enable_speex_noise_suppression"] = True
    return options


def _speex_available() -> bool:
    try:
        import speexdsp_ns  # noqa: F401
    except ImportError:
        return False
    return True


# Locally trained models live here, inside the package, so they ship and get
# version-controlled with the code that depends on them. openwakeword resolves
# a bare name only against its own bundled resources, so a custom name has to
# be turned into a path before it ever reaches Model().
MODELS_DIR = Path(__file__).resolve().parent.parent / "models"


def default_models() -> tuple[str, ...]:
    raw = os.environ.get(_MODEL_ENV, "").strip()
    if not raw:
        return ("alexa",)
    return tuple(name.strip() for name in raw.split(",") if name.strip())


def resolve_models(names: tuple[str, ...]) -> tuple[str, ...]:
    """Turn wake-model names into what openwakeword's Model() accepts.

    A name matching a file in MODELS_DIR becomes that path; anything else is
    passed through untouched so openwakeword's own "alexa"/"hey_jarvis" keep
    working, and an outright typo still fails loudly inside Model() rather than
    being silently swallowed here.

    An explicit path is honoured as-is, which is what makes it possible to
    A/B a freshly trained model without installing it first.
    """
    resolved = []
    for name in names:
        if os.sep in name or name.endswith(".onnx") or name.endswith(".tflite"):
            resolved.append(name)
            continue
        local = MODELS_DIR / f"{name}.onnx"
        resolved.append(str(local) if local.is_file() else name)
    return tuple(resolved)


def available_models() -> tuple[str, ...]:
    """Locally trained model names, for `friday hear` and error messages."""
    if not MODELS_DIR.is_dir():
        return ()
    return tuple(sorted(p.stem for p in MODELS_DIR.glob("*.onnx")))


DEFAULT_MODELS = ("alexa",)
# Scores below this are silence and noise; logging them at debug would emit
# 12.5 lines a second and bury the near-misses that actually diagnose a
# "wake word not working" report.
SCORE_LOG_FLOOR = 0.10
# Input-level landmarks for the probe's verdict, measured on this machine's
# built-in mic: a silent/dead stream sits near 0, an idle quiet room around
# 100, and actual speech in the low thousands.
DEAD_STREAM_LEVEL = 25.0
SPEECH_LEVEL = 600.0

# openWakeWord keeps 10 seconds of raw audio in a Python deque
# (deque(maxlen=sr*10) = 160,000 int objects) and, once per 80ms frame, does
#     list(self.raw_data_buffer)[-n_samples-480:]
# to get the newest ~1,760 samples. That materialises all 160,000 as Python
# ints and discards 99% of them. Profiled on this machine it was 25% of the
# daemon's entire idle CPU -- more than the melspectrogram model itself.
#
# Nothing in openwakeword reads further back than n_samples+480, so a one
# second buffer keeps a ~9x safety margin over the 1,760 actually needed while
# cutting the per-frame copy by 10x. Measured: 1.51ms -> 0.03ms per frame.
RAW_BUFFER_SECONDS = 1.0
TEST_WAV = Path(__file__).resolve().parent.parent / "test_data" / "alexa_test.wav"


def _defer_gated_inference(model: Model, vad_threshold: float) -> None:
    """Skip wake inference on frames whose score the VAD gate discards.

    openWakeWord zeroes a frame's scores unless Silero heard speech four to six
    frames earlier, but it runs the embedding and wake models first. That
    verdict is known before the frame, so on a gated frame the wake models do
    not run and the embedding is only queued. When the gate opens, the queued
    windows the wake models can still see are computed, one by one as the stock
    code does, so every returned score is bit-identical.

    Only `prediction_buffer` differs (0.0 for gated frames). openWakeWord reads
    it for `patience`, `debounce_time` and blocks under 80 ms, none of which
    the detector uses; `wake_tune` needs the raw scores and builds its own Model.
    """
    pre = model.preprocessor
    embed, get_features, predict = pre.embedding_model_predict, pre.get_features, model.predict
    vad_scores = model.vad.prediction_buffer
    queued: deque[np.ndarray] = deque(maxlen=max(model.model_inputs.values()))
    gated = False

    def lazy_embed(window: np.ndarray) -> np.ndarray:
        if len(window) != 1:  # construction and reset() embed a whole clip
            queued.clear()
            return embed(window)
        queued.append(window)
        return np.zeros(pre.feature_buffer.shape[1], dtype=np.float32)

    def lazy_features(*args, **kwargs) -> np.ndarray | None:
        if gated:
            return None
        for row, window in enumerate(queued, start=-len(queued)):
            pre.feature_buffer[row] = embed(window)
        queued.clear()
        return get_features(*args, **kwargs)

    def unless_gated(run):
        return lambda features: [[[0.0]]] if gated else run(features)

    def gated_predict(x: np.ndarray, *args, **kwargs):
        nonlocal gated
        # The three scores predict() reads as [-7:-4] once it has added its own.
        gated = max(list(vad_scores)[-6:-3], default=0.0) < vad_threshold
        return predict(x, *args, **kwargs)

    pre.embedding_model_predict = lazy_embed
    pre.get_features = lazy_features
    for name, run in model.model_prediction_function.items():
        model.model_prediction_function[name] = unless_gated(run)
    model.predict = gated_predict


@dataclass
class WakeDetection:
    """Handoff produced the moment a wake word fires.

    `preroll` is the buffered audio (pre-roll, in chunk order) up to and
    including the triggering frame. `live` is an asyncio.Queue that the
    detector keeps pushing subsequent frames into until `end()` is
    called; a consumer should drain `preroll` first, then read `live`
    until it yields None, giving a gapless, non-duplicated stream.
    """

    model: str
    score: float
    timestamp: float
    turn_id: str
    preroll: bytes
    preroll_samples: int
    preroll_seconds: float
    live: asyncio.Queue[bytes | None] = field(repr=False)


class WakeWordDetector:
    """Feeds fixed-size PCM frames through openWakeWord over a pre-roll ring buffer."""

    def __init__(
        self,
        model_names: tuple[str, ...] | None = None,
        threshold: float | None = None,
        preroll_chunks: int = PREROLL_CHUNKS,
        inference_framework: str = "onnx",
        warmup_chunks: int = WARMUP_CHUNKS,
        vad_threshold: float | None = None,
        min_hits: int | None = None,
        speex: bool | None = None,
    ) -> None:
        model_names = tuple(model_names or default_models())
        # An explicit threshold applies to every model and beats the env.
        self.threshold, self.thresholds = (
            (threshold, {}) if threshold is not None else thresholds_from_env(DEFAULT_THRESHOLD)
        )
        self.warmup_chunks = warmup_chunks
        self.model_names = model_names
        self.min_hits = (
            max(1, min_hits) if min_hits is not None
            else _env_int(_HITS_ENV, DEFAULT_MIN_HITS, low=1)
        )
        self._hits = 0
        # Warmup starts already satisfied. It is a property of a live capture
        # stream, not of the detector, so file-fed callers (tests, run_bench,
        # --file) stay exact and a wake word in the first 1.2s still fires.
        # `begin_stream()` is what arms it.
        self._fed = warmup_chunks
        options = _model_options(vad_threshold, speex)
        self.vad_threshold = options.get("vad_threshold", 0.0)
        self.speex = bool(options.get("enable_speex_noise_suppression"))
        self._model = Model(wakeword_models=list(resolve_models(model_names)),
                            inference_framework=inference_framework, **options)
        self._shrink_raw_buffer()
        # openwakeword's few multi-class models return a dict of labels; leave those alone.
        if self.vad_threshold > 0 and set(self._model.model_outputs.values()) == {1}:
            _defer_gated_inference(self._model, self.vad_threshold)
        events.emit("wake-init", models=",".join(self.model_names),
                    threshold=",".join(f"{n}={self.threshold_for(n)}" for n in model_names),
                    warmup=warmup_chunks, vad=self.vad_threshold, hits=self.min_hits,
                    speex=self.speex)
        self._ring: deque[bytes] = deque(maxlen=preroll_chunks)
        self._active_live: asyncio.Queue[bytes | None] | None = None

    def _shrink_raw_buffer(self) -> None:
        """Right-size openWakeWord's raw-audio deque (see RAW_BUFFER_SECONDS).

        Best-effort and silent on failure: this is a performance fix reaching
        into another library's internals, and a future version that renames the
        attribute must cost us CPU, never correctness.
        """
        try:
            pre = self._model.preprocessor
            keep = int(SAMPLE_RATE * RAW_BUFFER_SECONDS)
            if pre.raw_data_buffer.maxlen and pre.raw_data_buffer.maxlen > keep:
                pre.raw_data_buffer = deque(pre.raw_data_buffer, maxlen=keep)
        except Exception:  # noqa: BLE001
            pass

    def threshold_for(self, model: str) -> float:
        return self.thresholds.get(model, self.threshold)

    @property
    def ring_samples(self) -> int:
        return sum(len(c) // 2 for c in self._ring)

    @property
    def ring_seconds(self) -> float:
        return self.ring_samples / SAMPLE_RATE

    def begin_stream(self) -> None:
        """Arm warmup for a newly opened capture stream. Call once per stream."""
        self._fed = 0
        self._hits = 0
        self._ring.clear()

    def feed_chunk(self, chunk: bytes, span: TurnSpan | None = None) -> WakeDetection | None:
        """Feed one CHUNK_SAMPLES-sized frame of raw int16 PCM.

        If a live handoff is in progress (post-detection), the frame is
        forwarded straight to the live queue instead of the wake model,
        so the pre-roll/live seam never repeats or drops a chunk. Returns
        a WakeDetection the instant the wake word fires, else None.
        """
        if self._active_live is not None:
            self._active_live.put_nowait(chunk)
            return None

        return self._detect(chunk, span=span, handoff=True)

    def detect_chunk(self, chunk: bytes, span: TurnSpan | None = None) -> WakeDetection | None:
        """Detect without creating a second audio handoff.

        The assembled loop uses AudioCaptureService for pre-roll and live
        delivery; legacy file/benchmark callers keep `feed_chunk`'s queue.
        """
        return self._detect(chunk, span=span, handoff=False)

    def _detect(
        self,
        chunk: bytes,
        *,
        span: TurnSpan | None,
        handoff: bool,
    ) -> WakeDetection | None:

        self._ring.append(chunk)
        frame = np.frombuffer(chunk, dtype=np.int16)
        # Feed the model during warmup so its buffer is primed, but ignore the
        # verdict: the startup discontinuity is still inside the window.
        self._fed += 1
        scores = self._model.predict(frame)
        if self._fed <= self.warmup_chunks:
            return None
        # The model nearest (or furthest over) its own threshold speaks for
        # the frame, so a strict model's high score cannot mask a lenient
        # model that actually fired.
        name, score = (
            max(scores.items(), key=lambda kv: kv[1] / self.threshold_for(kv[0]))
            if scores else ("", 0.0)
        )
        if score >= SCORE_LOG_FLOOR:
            # A near-miss is the whole diagnosis for "it does not hear me":
            # steady 0.3s mean the voice is landing but under threshold,
            # while a flat 0.0 means the word being spoken is not the word
            # the model was trained on.
            events.debug("wake-score", model=name, score=float(score))
        if score < self.threshold_for(name):
            # A frame under threshold breaks the run: the debounce counts a
            # *consecutive* stretch of frames, not hits from several models.
            self._hits = 0
            return None
        self._hits += 1
        if self._hits < self.min_hits:
            return None
        self._hits = 0
        if span is not None:
            span.mark("speech_started")
        preroll = b"".join(self._ring)
        events.emit("wake", model=name, score=float(score),
                    preroll=f"{(len(preroll) // 2) / SAMPLE_RATE:.2f}s")
        live: asyncio.Queue[bytes | None] = asyncio.Queue()
        if handoff:
            self._active_live = live
        return WakeDetection(
            model=name,
            score=float(score),
            timestamp=time.time(),
            turn_id=span.turn_id if span is not None else "",
            preroll=preroll,
            preroll_samples=len(preroll) // 2,
            preroll_seconds=(len(preroll) // 2) / SAMPLE_RATE,
            live=live,
        )

    def end_handoff(self, live: asyncio.Queue[bytes | None] | None = None) -> None:
        """Signal the current live queue is done and resume wake detection.

        Pass `live` to make the release detection-scoped. Turns can overlap
        (a barge-in starts a new handoff while the previous turn is still
        unwinding), and an unscoped release from the OLD turn would close the
        NEW turn's queue, starving it of audio. With `live` given, a stale
        caller is a no-op instead.
        """
        if self._active_live is None:
            return
        if live is not None and self._active_live is not live:
            return
        self._active_live.put_nowait(None)
        self._active_live = None
        self._ring.clear()


async def capture_loop(detector: WakeWordDetector, on_detection, span: TurnSpan | None = None) -> None:
    """Continuously capture mic audio and feed it through `detector`."""
    from friday.audio import AudioCaptureService, AudioResourceManager
    from friday.voice import indicator

    stop = asyncio.Event()
    manager = AudioResourceManager(on_open=detector.begin_stream)
    capture = AudioCaptureService(manager)
    indicator.set_state(indicator.State.IDLE)
    await manager.start()
    capture_task = asyncio.create_task(capture.run(stop))
    try:
        async for chunk in capture.wake_chunks():
            detection = detector.feed_chunk(chunk, span=span)
            if detection is not None:
                # Set state here, not in feed_chunk: run_bench() times that
                # call for the wake-latency gate, and a file write inside it
                # would inflate the measured number.
                indicator.set_state(indicator.State.LISTENING)
                on_detection(detection)
    finally:
        stop.set()
        capture.reset()
        capture_task.cancel()
        await asyncio.gather(capture_task, return_exceptions=True)
        await manager.stop()


async def probe(seconds: float = 20.0, threshold: float | None = None,
                models: tuple[str, ...] | None = None) -> int:
    """Live mic probe: print input level and wake score once a second.

    This exists because "the wake word does not work" has three completely
    different causes that look identical from the outside, and this separates
    them in one run:

      level 0, score 0    -> no audio arriving at all (routing/permissions)
      level high, score 0 -> audio is fine, the spoken word is not the model's
      level high, score .3-.5 -> heard, but under threshold (accent/distance)

    It opens its own capture stream alongside the daemon rather than asking the
    daemon for scores. PipeWire multiplexes readers, so this observes the same
    audio without taking the microphone away from her -- a diagnostic that
    silences the thing being diagnosed is useless.
    """
    import numpy as np
    import sounddevice as sd

    from friday.voice import devices

    routing = devices.apply()
    detector = WakeWordDetector(threshold=threshold, model_names=models)
    detector.begin_stream()
    print(f"source: {routing.source or 'default'}"
          f"{'  (degraded: ' + routing.reason + ')' if routing.degraded else ''}")
    print(f"models: {', '.join(f'{n} ({detector.threshold_for(n)})' for n in detector.model_names)}")
    print(f"speak the wake word; {seconds:.0f}s\n")
    print(f"{'time':>5}  {'level':>6}  {'score':>6}  best-model")

    loop = asyncio.get_running_loop()
    queue: asyncio.Queue[bytes] = asyncio.Queue()
    sd.default.device = None

    def _callback(indata, frames, time_info, status) -> None:
        loop.call_soon_threadsafe(queue.put_nowait, bytes(indata))

    t0 = time.time()
    peak_score, peak_model, fires, peak_level = 0.0, "-", 0, 0.0
    win_level, win_score, win_model, win_n = 0.0, 0.0, "-", 0
    next_report = 1.0
    with sd.RawInputStream(samplerate=SAMPLE_RATE, blocksize=CHUNK_SAMPLES,
                           dtype="int16", channels=1, callback=_callback,
                           device=devices.input_device()):
        while True:
            elapsed = time.time() - t0
            if elapsed >= seconds:
                break
            try:
                chunk = await asyncio.wait_for(queue.get(), timeout=seconds - elapsed)
            except TimeoutError:
                break
            frame = np.frombuffer(chunk, dtype=np.int16).astype(np.float32)
            level = float(np.sqrt(np.mean(frame * frame))) if frame.size else 0.0
            scores = detector._model.predict(np.frombuffer(chunk, dtype=np.int16))
            detector._fed += 1
            top, score = ("-", 0.0)
            if scores:
                top, score = max(scores.items(), key=lambda kv: kv[1])
                score = float(score)
            warm = detector._fed > detector.warmup_chunks
            fired = warm and score >= detector.threshold_for(top)
            win_level = max(win_level, level)
            peak_level = max(peak_level, level)
            win_n += 1
            if warm and score > win_score:
                win_score, win_model = score, top
            if fired:
                fires += 1
            if warm and score > peak_score:
                peak_score, peak_model = score, top
            if elapsed >= next_report:
                bar = "#" * min(20, int(win_level / 400))
                flag = "  <-- WAKE" if win_score >= detector.threshold_for(win_model) else ""
                print(f"{elapsed:5.1f}  {win_level:6.0f}  {win_score:6.3f}  "
                      f"{win_model:<12} {bar}{flag}")
                win_level, win_score, win_model, win_n = 0.0, 0.0, "-", 0
                next_report = elapsed + 1.0

    print(f"\npeak score {peak_score:.3f} ({peak_model}), fires {fires}")
    peak_threshold = detector.threshold_for(peak_model)
    if fires:
        print("verdict: wake detection works.")
    elif peak_score >= peak_threshold * 0.5:
        print(f"verdict: heard but under threshold ({peak_score:.3f} < {peak_threshold}). "
              f"Speak closer, run `friday tune-wake`, or lower it.")
    elif peak_level < DEAD_STREAM_LEVEL:
        # A dead stream scores 0.0 exactly like a wrong word does, so it is
        # checked first -- blaming the phrase here sends the user off fixing
        # the wrong thing. Measured on this machine: a genuinely silent stream
        # sits near 0, a quiet room around 100, speech in the thousands.
        print("verdict: no audio reached the detector at all. The wake word is "
              "not the problem -- check routing with `friday doctor`.")
    elif peak_level < SPEECH_LEVEL:
        print(f"verdict: audio is arriving but never rose above room level "
              f"(peak {peak_level:.0f}). Nothing was said loudly enough to "
              f"judge the wake word -- try again, closer to the mic.")
    else:
        print("verdict: no wake-word signal. The input level moved, so the audio "
              "is fine and the word you said is not the word the model knows.")
        print(f"  loaded: {', '.join(detector.model_names)}")
        local = available_models()
        if local:
            print(f"  trained locally: {', '.join(local)}")
        print("  switch with FRIDAY_WAKE_MODEL=<name> (comma-separated for several)")
    return 0 if fires else 1


def _iter_wav_chunks(path: Path) -> list[bytes]:
    with wave.open(str(path), "rb") as w:
        assert w.getframerate() == SAMPLE_RATE
        assert w.getsampwidth() == 2
        assert w.getnchannels() == 1
        raw = w.readframes(w.getnframes())
    chunks = []
    for i in range(0, len(raw), CHUNK_SAMPLES * 2):
        piece = raw[i : i + CHUNK_SAMPLES * 2]
        if len(piece) < CHUNK_SAMPLES * 2:
            piece = piece + b"\x00" * (CHUNK_SAMPLES * 2 - len(piece))
        chunks.append(piece)
    return chunks


def run_bench(wav_path: Path = TEST_WAV, iterations: int = 20, seed: int = 0) -> list[float]:
    """Feed `wav_path` through the real detector `iterations` times with varied
    silent lead-in (shifts frame alignment) and background noise, measuring
    wall time of the single feed_chunk() call that fires detection.
    """
    rng = random.Random(seed)
    base = _iter_wav_chunks(wav_path)
    latencies_ms: list[float] = []
    for _ in range(iterations):
        detector = WakeWordDetector()
        lead_samples = rng.randint(0, CHUNK_SAMPLES - 1)
        lead = (np.random.default_rng(rng.randint(0, 2**31)).normal(0, 50, lead_samples).astype(np.int16)).tobytes()
        prefix_silence = b"\x00" * (SAMPLE_RATE)  # 1s silence before the word
        raw = prefix_silence + lead + b"".join(base)
        chunks = [raw[i : i + CHUNK_SAMPLES * 2] for i in range(0, len(raw), CHUNK_SAMPLES * 2)]
        if len(chunks[-1]) < CHUNK_SAMPLES * 2:
            chunks[-1] = chunks[-1] + b"\x00" * (CHUNK_SAMPLES * 2 - len(chunks[-1]))
        fired = False
        for chunk in chunks:
            t0 = time.perf_counter()
            detection = detector.feed_chunk(chunk)
            t1 = time.perf_counter()
            if detection is not None:
                latencies_ms.append((t1 - t0) * 1000.0)
                fired = True
                break
        if not fired:
            raise RuntimeError("bench iteration failed to detect the wake word")
    return latencies_ms


def _percentile(values: list[float], pct: float) -> float:
    s = sorted(values)
    idx = min(len(s) - 1, int(round(pct / 100.0 * (len(s) - 1))))
    return s[idx]


async def _listen_main() -> None:
    detector = WakeWordDetector()

    def _on_detection(detection: WakeDetection) -> None:
        ts = time.strftime("%Y-%m-%dT%H:%M:%S", time.localtime(detection.timestamp))
        print(
            f"{ts} wake={detection.model} score={detection.score:.3f} "
            f"preroll={detection.preroll_samples}samples ({detection.preroll_seconds:.2f}s)"
        )
        detector.end_handoff()

    with start_turn("reflex") as span:
        await capture_loop(detector, _on_detection, span=span)


def main() -> int:
    parser = argparse.ArgumentParser(prog="python -m friday.voice.wake")
    parser.add_argument("--listen", action="store_true", help="run live mic capture + detection")
    parser.add_argument("--bench", action="store_true", help="benchmark detection latency against test_data/alexa_test.wav")
    parser.add_argument("--iterations", type=int, default=20)
    args = parser.parse_args()

    if args.bench:
        latencies = run_bench(iterations=args.iterations)
        p50, p90, p99 = _percentile(latencies, 50), _percentile(latencies, 90), _percentile(latencies, 99)
        print(f"n={len(latencies)} p50={p50:.2f}ms p90={p90:.2f}ms p99={p99:.2f}ms")
        return 0

    if args.listen:
        asyncio.run(_listen_main())
        return 0

    parser.print_help()
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
