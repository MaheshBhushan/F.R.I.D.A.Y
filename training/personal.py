"""Turn the user's own wake recordings into training clips.

`friday tune-wake record` leaves ~/.friday/wake-tune/{friday,hey_friday,
background}.wav. Measured on those (2026-12-12), the synthetic-only models
scored 0.00 on most of the user's real phrases: Piper voices did not cover his
voice and room. This adds what they lacked.

- Each phrase is cut out with Silero VAD. The last `--holdout` phrases of
  each recording go to `positive_real_test/` untouched, so a model can be
  judged on phrases it never saw.
- The rest go to `positive_real/`, each as `--copies` variants with a random
  gain, a +-8% speed change and noise from the background recording at a
  random level. Nine phrases cannot teach a model anything on their own; as
  variants they move the decision boundary toward one real voice.
- The background recording is cut into 2 s slices for `adversarial_real/`:
  real room sound that must never wake her.

Re-running replaces these three directories and nothing else.
"""

from __future__ import annotations

import argparse
import random
import shutil
import wave
from pathlib import Path

import numpy as np
from openwakeword.vad import VAD

SAMPLE_RATE = 16000
FRAME = 1280
SOURCE = Path.home() / ".friday" / "wake-tune"
TARGETS = ("friday", "hey_friday")
SPEECH = 0.5
# Silence kept around each phrase: enough for the onset and the trailing
# consonant, short enough that a phrase plus padding stays under the 2 s
# window features.py places it in.
PAD_BEFORE, PAD_AFTER = 0.25, 0.3
SLICE_SECONDS = 2.0


def read(path: Path) -> np.ndarray:
    with wave.open(str(path), "rb") as w:
        assert w.getframerate() == SAMPLE_RATE and w.getnchannels() == 1
        return np.frombuffer(w.readframes(w.getnframes()), dtype=np.int16)


def write(path: Path, audio: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(SAMPLE_RATE)
        w.writeframes(audio.astype(np.int16).tobytes())


def phrases(audio: np.ndarray) -> list[np.ndarray]:
    """Each spoken phrase, found by VAD; runs closer than 0.4 s join.

    Scored through `VAD.__call__`, the path openWakeWord's runtime gate uses:
    `VAD.predict` on single frames scored most of these phrases under 0.5.
    """
    vad = VAD()
    speech = []
    for i in range(0, len(audio) - FRAME + 1, FRAME):
        vad(audio[i:i + FRAME])
        speech.append(vad.prediction_buffer[-1] >= SPEECH)
    runs: list[list[int]] = []
    for i, on in enumerate(speech):
        if not on:
            continue
        if runs and i - runs[-1][1] <= 5:
            runs[-1][1] = i
        else:
            runs.append([i, i])
    out = []
    for start, end in runs:
        lo = max(0, start * FRAME - int(PAD_BEFORE * SAMPLE_RATE))
        hi = min(len(audio), (end + 1) * FRAME + int(PAD_AFTER * SAMPLE_RATE))
        out.append(audio[lo:hi])
    return out


def variant(clip: np.ndarray, noise: np.ndarray, rng: random.Random) -> np.ndarray:
    """One augmented copy: speed, gain, then room noise at a random level."""
    speed = rng.uniform(0.92, 1.08)
    n = int(len(clip) / speed)
    x = np.interp(np.linspace(0, len(clip) - 1, n), np.arange(len(clip)),
                  clip.astype(np.float32))
    x *= 10 ** (rng.uniform(-6, 8) / 20)
    start = rng.randint(0, len(noise) - n)
    x += noise[start:start + n].astype(np.float32) * rng.uniform(0.0, 1.5)
    return np.clip(x, -32768, 32767)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", type=Path, default=SOURCE)
    ap.add_argument("--clips", type=Path, default=Path("clips"))
    ap.add_argument("--copies", type=int, default=150)
    ap.add_argument("--holdout", type=int, default=3)
    ap.add_argument("--exclude", default="",
                    help="phrases to drop, as target:index (e.g. friday:12), "
                         "for a cough or a cue the VAD took for speech")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    rng = random.Random(args.seed)
    noise = read(args.source / "background.wav")
    # Variants get the room without its talk (see features.ROOM_TONE_VAD); the
    # talk itself stays useful as a negative in the background slices.
    from features import _room_tone
    tone = _room_tone(args.source / "background.wav")
    if tone is None:
        ap.error("background.wav has no speech-free part to use as room tone")
    excluded = {tuple(item.split(":")) for item in args.exclude.split(",") if item}
    for target in TARGETS:
        cut = [p for i, p in enumerate(phrases(read(args.source / f"{target}.wav")))
               if (target, str(i)) not in excluded]
        split = max(len(cut) - args.holdout, 0)
        train, test = cut[:split], cut[split:]
        root = args.clips / target
        for name in ("positive_real", "positive_real_test", "adversarial_real"):
            shutil.rmtree(root / name, ignore_errors=True)
        for i, clip in enumerate(test):
            write(root / "positive_real_test" / f"{i}.wav", clip)
        for i, clip in enumerate(train):
            for k in range(args.copies):
                write(root / "positive_real" / f"{i}_{k}.wav", variant(clip, tone, rng))
        step = int(SLICE_SECONDS * SAMPLE_RATE)
        slices = [noise[i:i + step] for i in range(0, len(noise) - step + 1, step // 2)]
        for i, piece in enumerate(slices):
            write(root / "adversarial_real" / f"{i}.wav", piece)
        print(f"{target}: {len(cut)} phrases -> {len(train)} x {args.copies} train, "
              f"{len(test)} held out; {len(slices)} background slices")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
