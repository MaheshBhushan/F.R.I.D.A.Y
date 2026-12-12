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
GRID = tuple(round(x, 2) for x in np.arange(0.05, 0.96, 0.05))
HITS = (1, 2, 3)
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
    """Per-frame scores of one recording: `scores[model]` and RMS `levels`."""

    scores: dict[str, np.ndarray]
    levels: np.ndarray


def score_clip(path: Path, models: tuple[str, ...]) -> Clip:
    """Replay a recording through a fresh detector built as the daemon builds it."""
    detector = wake.WakeWordDetector(threshold=0.5, model_names=models)
    rows: list[dict[str, float]] = []
    levels = []
    for i, chunk in enumerate(wake._iter_wav_chunks(path)):
        frame = np.frombuffer(chunk, dtype=np.int16)
        predicted = detector._model.predict(frame)
        if i < wake.WARMUP_CHUNKS:
            continue
        rows.append(predicted)
        levels.append(float(np.sqrt(np.mean(frame.astype(np.float32) ** 2))))
    names = list(rows[0]) if rows else []
    return Clip({n: np.array([r[n] for r in rows]) for n in names}, np.array(levels))


def utterances(levels: np.ndarray) -> list[tuple[int, int]]:
    """Frame windows of each spoken phrase, extended by the score lag.

    Speech is any frame well above the room's floor; runs closer than 0.4 s
    join, and a window never reaches into the next phrase.
    """
    if not levels.size:
        return []
    loud = levels > max(4 * float(np.percentile(levels, 20)), 300.0)
    runs: list[list[int]] = []
    for i in np.flatnonzero(loud):
        if runs and i - runs[-1][1] <= 5:
            runs[-1][1] = int(i)
        else:
            runs.append([int(i), int(i)])
    runs = [r for r in runs if r[1] - r[0] >= 1]
    windows = []
    for k, (start, end) in enumerate(runs):
        stop = min(end + SCORE_LAG_FRAMES, runs[k + 1][0] if k + 1 < len(runs) else len(levels))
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
    caught: int
    total: int
    false_wakes: int
    margin: float

    def env(self) -> dict[str, str]:
        return {
            wake.THRESHOLD_ENV: ",".join(f"{n}={t:g}" for n, t in self.thresholds.items()),
            "FRIDAY_WAKE_HITS": str(self.hits),
        }


def evaluate(phrases: list[Clip], background: Clip, thresholds: dict[str, float],
             hits: int) -> Setting:
    """How a setting does on the recordings: caught phrases, background wakes."""
    names = list(thresholds)
    t = np.array([thresholds[n] for n in names])[:, None]

    def fired(clip: Clip) -> np.ndarray:
        matrix = np.stack([clip.scores[n] for n in names])
        return _fires((matrix >= t).any(axis=0), hits)

    caught = total = 0
    pos_margin = np.inf
    for clip in phrases:
        on = fired(clip)
        for start, stop in utterances(clip.levels):
            total += 1
            if on[start:stop].any():
                caught += 1
                peak = max(float(clip.scores[n][start:stop].max()) - thresholds[n] for n in names)
                pos_margin = min(pos_margin, peak)
    neg_margin = min(thresholds[n] - float(background.scores[n].max(initial=0.0)) for n in names)
    return Setting(dict(thresholds), hits, caught, total, _events(fired(background)),
                   float(min(pos_margin, neg_margin)))


def search(phrases: list[Clip], background: Clip, current_hits: int) -> Setting:
    """Zero background wakes first, then most phrases caught, then margin.

    Ties keep the current debounce, so a retune never changes more than the
    recordings ask for.
    """
    names = list(background.scores)
    best: Setting | None = None
    best_key = None
    for hits in HITS:
        for combo in itertools.product(GRID, repeat=len(names)):
            setting = evaluate(phrases, background, dict(zip(names, combo, strict=True)), hits)
            key = (-setting.false_wakes, setting.caught, round(setting.margin, 2),
                   hits == current_hits)
            if best_key is None or key > best_key:
                best, best_key = setting, key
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
