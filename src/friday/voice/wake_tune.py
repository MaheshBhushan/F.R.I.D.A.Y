"""Tune wake thresholds on the user's own mic and room.

Record the wake phrases a known number of times and a stretch of ordinary
background (talking, music, typing), replay both through the daemon's exact
model setup (VAD, Speex), then search per-model thresholds and the
consecutive-frame debounce. A setting must not fire anywhere in the
background; among those, the one that catches the most phrases with the widest
margin on both sides wins.
"""

from __future__ import annotations

import itertools
import os
import wave
from dataclasses import dataclass
from functools import cached_property
from pathlib import Path

import numpy as np

from friday.core.paths import ENV_PATH, FRIDAY_HOME
from friday.voice import wake

TUNE_DIR = FRIDAY_HOME / "wake-tune"
# What to say for each recording, and how often. The phrase clips are short
# on purpose: ten repetitions with a pause is all the search needs.
PHRASES = {"friday": "friday", "hey_friday": "hey friday"}
SAY_TIMES = 10
PHRASE_SECONDS = 35.0
BACKGROUND_SECONDS = 120.0
# The models were trained for 0.5. Below 0.3, a few minutes of background
# cannot show the false-wake rate: measured on this mic, the background
# scored 0.00 everywhere, so the search picked 0.05.
GRID = tuple(round(x, 2) for x in np.arange(0.3, 0.96, 0.05))
HITS = (1, 2, 3)
# 0 turns the gate off. The daemon's default is 0.5.
VAD_GRID = (0.0, 0.2, 0.35, 0.5)
# Scores lag speech: the feature window is about a second wide.
SCORE_LAG_FRAMES = 13
FRAME_SECONDS = wake.CHUNK_SAMPLES / wake.SAMPLE_RATE


def record(path: Path, seconds: float) -> None:
    """Record mono 16 kHz int16 from the same source the daemon listens on."""
    import sounddevice as sd

    from friday.voice import devices

    devices.apply()
    audio = sd.rec(int(seconds * wake.SAMPLE_RATE), samplerate=wake.SAMPLE_RATE,
                   channels=1, dtype="int16", device=devices.input_device())
    sd.wait()
    path.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(wake.SAMPLE_RATE)
        w.writeframes(audio.tobytes())


@dataclass
class Clip:
    """One recording, scored once and filtered many times.

    `scores[speex][model]` are the raw per-frame model scores with Speex off
    or on, `vad[speex]` the gate score openWakeWord compares with
    `vad_threshold` for each frame, and `levels` the RMS input level.
    """

    scores: dict[bool, dict[str, np.ndarray]]
    vad: dict[bool, np.ndarray]

    @cached_property
    def windows(self) -> list[tuple[int, int]]:
        return utterances(self.vad[False])

    @property
    def seconds(self) -> float:
        return self.vad[False].size * FRAME_SECONDS

    def gated(self, speex: bool, vad: float) -> dict[str, np.ndarray]:
        """Scores as the daemon sees them: a frame without speech scores 0."""
        raw = self.scores[speex]
        if vad <= 0:
            return raw
        keep = self.vad[speex] >= vad
        return {n: np.where(keep, s, 0.0) for n, s in raw.items()}


def score_clip(path: Path, models: tuple[str, ...]) -> Clip:
    """Replay a recording through the daemon's models, with Speex off and on.

    openWakeWord stores each raw score in `prediction_buffer` before its VAD
    gate zeroes the returned one, and the gate reads VAD frames 4-6 back. Both
    are kept, so one pass per Speex setting covers every VAD threshold.
    """
    from openwakeword.model import Model

    chunks = wake._iter_wav_chunks(path)
    cut = wake.WARMUP_CHUNKS
    scores: dict[bool, dict[str, np.ndarray]] = {}
    vad: dict[bool, np.ndarray] = {}
    for speex in (False, True) if wake._speex_available() else (False,):
        model = Model(wakeword_models=list(wake.resolve_models(models)),
                      inference_framework="onnx", vad_threshold=1.0,
                      enable_speex_noise_suppression=speex)
        rows, gate = [], []
        for chunk in chunks:
            model.predict(np.frombuffer(chunk, dtype=np.int16))
            rows.append({n: buf[-1] for n, buf in model.prediction_buffer.items()})
            recent = list(model.vad.prediction_buffer)[-7:-4]
            gate.append(max(recent) if recent else 0.0)
        scores[speex] = {n: np.array([r[n] for r in rows[cut:]]) for n in rows[0]} if rows else {}
        vad[speex] = np.array(gate[cut:])
    return Clip(scores, vad)


# Silero's speech score. A level threshold missed half of a quiet speaker's
# phrases; the VAD found every one.
SPEECH_VAD = 0.5


def utterances(speech: np.ndarray) -> list[tuple[int, int]]:
    """Frame windows of each spoken phrase, extended by the score lag.

    `speech` is the per-frame VAD gate score. Runs closer than 0.4 s join, and
    a window never reaches into the next phrase.
    """
    runs: list[list[int]] = []
    for i in np.flatnonzero(speech >= SPEECH_VAD):
        if runs and i - runs[-1][1] <= 5:
            runs[-1][1] = int(i)
        else:
            runs.append([int(i), int(i)])
    runs = [r for r in runs if r[1] - r[0] >= 1]
    windows = []
    for k, (start, end) in enumerate(runs):
        stop = min(end + SCORE_LAG_FRAMES, runs[k + 1][0] if k + 1 < len(runs) else speech.size)
        windows.append((start, stop))
    return windows


def _fires(over: np.ndarray, hits: int) -> np.ndarray:
    """Frames where `hits` consecutive frames have been over threshold."""
    if hits == 1:
        return over
    run = np.convolve(over.astype(np.int8), np.ones(hits, dtype=np.int8), "full")[: over.size]
    return run >= hits


def _events(fired: np.ndarray) -> int:
    """Distinct wakes: the detector resets after firing, so a run counts once."""
    return int(np.count_nonzero(fired & ~np.concatenate(([False], fired[:-1]))))


@dataclass
class Setting:
    thresholds: dict[str, float]
    hits: int
    vad: float
    speex: bool
    caught: int = 0
    total: int = 0
    false_wakes: int = 0
    margin: float = 0.0

    def env(self) -> dict[str, str]:
        return {
            wake.THRESHOLD_ENV: ",".join(f"{n}={t:g}" for n, t in self.thresholds.items()),
            "FRIDAY_WAKE_HITS": str(self.hits),
            "FRIDAY_WAKE_VAD": f"{self.vad:g}",
            "FRIDAY_WAKE_SPEEX": "1" if self.speex else "0",
        }


def evaluate(phrases: list[Clip], background: Clip, setting: Setting) -> Setting:
    """Score `setting` on the recordings: phrases caught, background wakes."""
    names = list(setting.thresholds)
    t = np.array([setting.thresholds[n] for n in names])[:, None]
    caught = total = 0
    pos_margin = np.inf
    for clip in phrases:
        scores = clip.gated(setting.speex, setting.vad)
        on = _fires((np.stack([scores[n] for n in names]) >= t).any(axis=0), setting.hits)
        for start, stop in clip.windows:
            total += 1
            if on[start:stop].any():
                caught += 1
                pos_margin = min(pos_margin, max(
                    float(scores[n][start:stop].max()) - setting.thresholds[n] for n in names))
    noise = background.gated(setting.speex, setting.vad)
    wakes = _events(_fires((np.stack([noise[n] for n in names]) >= t).any(axis=0), setting.hits))
    neg_margin = min(setting.thresholds[n] - float(noise[n].max(initial=0.0)) for n in names)
    return Setting(dict(setting.thresholds), setting.hits, setting.vad, setting.speex,
                   caught, total, wakes, float(min(pos_margin, neg_margin)))


def search(phrases: list[Clip], background: Clip, current: Setting) -> Setting:
    """Zero background wakes first, then most phrases caught, then margin.

    Remaining ties prefer stronger filters (they guard against noise the
    recording did not contain), then the current debounce.
    """
    names = list(background.scores[False])
    best: Setting | None = None
    best_key = None
    for speex, vad, hits in itertools.product(background.scores, VAD_GRID, HITS):
        for combo in itertools.product(GRID, repeat=len(names)):
            trial = Setting(dict(zip(names, combo, strict=True)), hits, vad, speex)
            result = evaluate(phrases, background, trial)
            key = (-result.false_wakes, result.caught, round(result.margin, 2),
                   vad, speex, hits == current.hits)
            if best_key is None or key > best_key:
                best, best_key = result, key
    assert best is not None
    return best


def write_env(values: dict[str, str], path: Path = ENV_PATH) -> None:
    """Upsert `export KEY=value` lines, keeping every other line and the mode."""
    lines = path.read_text().splitlines() if path.exists() else []
    pending = dict(values)
    out = []
    for line in lines:
        key = line.strip().removeprefix("export ").partition("=")[0].strip()
        if key in pending:
            out.append(f"export {key}={pending.pop(key)}")
        else:
            out.append(line)
    out += [f"export {k}={v}" for k, v in pending.items()]
    tmp = path.with_suffix(".tmp")
    tmp.write_text("\n".join(out) + "\n")
    os.chmod(tmp, path.stat().st_mode & 0o777 if path.exists() else 0o600)
    os.replace(tmp, path)
