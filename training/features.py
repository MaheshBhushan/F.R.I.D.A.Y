"""Turn synthesised WAV clips into openWakeWord feature arrays.

The feature extractor is openWakeWord's own melspectrogram + Google
speech_embedding ONNX pair, not a reimplementation. That matters more than it
sounds: the trained head is only valid for the exact features it saw, and a
subtly different mel scale or frame hop produces a model that scores well in
training and never fires in the room.

Window arithmetic, measured rather than assumed (see the shape probe in the
session log): the embedding model consumes 76 mel frames with a stride of 8, so
N embeddings need 76 + (N-1)*8 mel frames. The wake models take [1, 16, 96],
and 2.00s of 16kHz audio yields exactly 16 embeddings. Hence CLIP_SECONDS.
"""

from __future__ import annotations

import argparse
import os
import random
import sys
import wave
import zlib
from pathlib import Path

import numpy as np

SAMPLE_RATE = 16000
CLIP_SECONDS = 2.00
CLIP_SAMPLES = int(SAMPLE_RATE * CLIP_SECONDS)
EMBEDDINGS = 16
EMBEDDING_DIM = 96


def _read_wav(path: Path) -> "np.ndarray | None":
    """Read a mono int16 WAV, resampling to 16kHz if needed."""
    try:
        with wave.open(str(path), "rb") as w:
            if w.getsampwidth() != 2:
                return None
            rate, channels = w.getframerate(), w.getnchannels()
            raw = w.readframes(w.getnframes())
    except (OSError, wave.Error):
        return None
    audio = np.frombuffer(raw, dtype=np.int16)
    if channels > 1:
        audio = audio.reshape(-1, channels).mean(axis=1).astype(np.int16)
    if rate != SAMPLE_RATE:
        # Linear resample. The generator emits 22050Hz and the feature
        # extractor is fixed at 16k; a higher-order filter is not worth it
        # here because the mel front-end discards most of what it would
        # preserve, and this runs over tens of thousands of clips.
        n_out = int(round(len(audio) * SAMPLE_RATE / rate))
        if n_out < 2:
            return None
        src = np.linspace(0.0, len(audio) - 1, n_out)
        audio = np.interp(src, np.arange(len(audio)), audio).astype(np.int16)
    return audio


def _place(audio: np.ndarray, rng: random.Random) -> np.ndarray:
    """Pad/crop to exactly CLIP_SAMPLES with the phrase at a random offset.

    Random placement, not fixed: at run time the phrase can land anywhere in
    the sliding window, and a model trained with it always ending at the same
    sample learns that alignment as a feature. Measured as the difference
    between a model that fires reliably and one that fires only when you
    happen to start speaking on a window boundary.
    """
    if len(audio) >= CLIP_SAMPLES:
        start = rng.randint(0, len(audio) - CLIP_SAMPLES)
        return audio[start:start + CLIP_SAMPLES]
    room = CLIP_SAMPLES - len(audio)
    lead = rng.randint(0, room)
    return np.concatenate([
        np.zeros(lead, dtype=np.int16),
        audio,
        np.zeros(room - lead, dtype=np.int16),
    ])


# Room sound laid under every training window. A real microphone never
# delivers exact zeros, and heads trained on zero-padded clips learned the
# zeros: measured 2026-12-12, the shipped friday head caught 10/10 of the
# user's phrases padded with zeros and 6/10 padded with his room tone (RMS 78).
NOISE_PATH = Path.home() / ".friday" / "wake-tune" / "background.wav"
_NOISE: dict[str, "np.ndarray | None"] = {}
# Frames of the room recording with a VAD score under this are room tone.
# Speech under every positive taught the head "someone is talking": with the
# whole recording (22% speech) as noise, 26 false wakes an hour.
ROOM_TONE_VAD = 0.1


def _room_tone(path: "Path | None") -> "np.ndarray | None":
    """The speech-free frames of a room recording, joined."""
    audio = _read_wav(path) if path and path.exists() else None
    if audio is None:
        return None
    from openwakeword.vad import VAD

    vad, keep = VAD(), []
    for i in range(0, len(audio) - 1280 + 1, 1280):
        frame = audio[i:i + 1280]
        vad(frame)
        if vad.prediction_buffer[-1] < ROOM_TONE_VAD:
            keep.append(frame)
    return np.concatenate(keep) if keep else None


def _room(window: np.ndarray, rng: random.Random, noise_path: "Path | None") -> np.ndarray:
    """`window` with room sound added across all of it, phrase included.

    Room tone at a random level when there is a recording, always over a
    little Gaussian hiss, so no sample is ever digital silence.
    """
    key = str(noise_path)
    if key not in _NOISE:
        _NOISE[key] = _room_tone(noise_path)
    noise = _NOISE[key]
    gen = np.random.default_rng(rng.getrandbits(32))
    x = window.astype(np.float32) + gen.normal(0.0, rng.uniform(2.0, 40.0), len(window))
    if noise is not None and len(noise) > len(window):
        start = rng.randint(0, len(noise) - len(window))
        x += noise[start:start + len(window)].astype(np.float32) * rng.uniform(0.1, 1.5)
    return np.clip(x, -32768, 32767).astype(np.int16)


GAP_SAMPLES = 7680          # 0.48s of silence between clips, a whole number
                            # of 1280-sample frames so the 2.00s window that
                            # follows lands on a frame boundary.


def _stream_shard(job: tuple) -> np.ndarray:
    """Streaming-path features for one shard of clips.

    THIS is the function that has to match inference. openWakeWord computes
    melspectrograms differently when streaming than when embedding a whole clip
    -- its own docstring calls the difference "slight numerical issues" -- and a
    head trained on `embed_clips` output scored 0.94 recall offline while firing
    0/20 through `Model.predict`. Measured max-abs feature difference was 29.5
    against a feature std of 16.7: the same audio, far outside the distribution
    the head was fitted on.

    Clips are fed back to back through ONE AudioFeatures with a silence gap
    rather than resetting per clip: reset() re-embeds 4s of random audio, which
    over 40k clips costs more than the extraction itself, and residual state
    from the previous clip is exactly what happens with a live microphone.
    """
    from openwakeword.utils import AudioFeatures

    paths, seed, noise_path = job
    af = AudioFeatures()
    rng = random.Random(seed)
    silence = np.zeros(GAP_SAMPLES, dtype=np.int16)
    out, skipped = [], 0
    for path in paths:
        audio = _read_wav(Path(path))
        if audio is None or audio.size == 0:
            skipped += 1
            continue
        placed = _room(_place(audio, rng), rng, noise_path)
        for chunk in (_room(silence, rng, noise_path), placed):
            for i in range(0, len(chunk), 1280):
                af(chunk[i:i + 1280])
        # The trailing 16 embeddings now cover exactly the 2.00s window.
        window = af.get_features(EMBEDDINGS)
        if window.shape[1:] == (EMBEDDINGS, EMBEDDING_DIM):
            out.append(window[:1])
    if not out:
        return np.zeros((0, EMBEDDINGS, EMBEDDING_DIM), dtype=np.float32)
    return np.concatenate(out).astype(np.float32)


def compute_streaming(paths: list, seed: int = 0,
                      workers: int = 0, noise_path: "Path | None" = None) -> np.ndarray:
    """Streaming-path features, sharded across cores.

    Single-threaded this is ~90 minutes for 42k clips because every 80ms frame
    costs two ONNX calls; sharded it is bounded by the slowest core.
    """
    import multiprocessing as mp

    workers = workers or max(1, min(8, (os.cpu_count() or 2) - 1))
    shards = [list(paths[i::workers]) for i in range(workers)]
    jobs = [(shard, seed + i, noise_path) for i, shard in enumerate(shards) if shard]
    print(f"    streaming path: {len(paths)} clips across {len(jobs)} workers",
          flush=True)
    with mp.Pool(len(jobs)) as pool:
        parts = pool.map(_stream_shard, jobs)
    parts = [p for p in parts if len(p)]
    if not parts:
        return np.zeros((0, EMBEDDINGS, EMBEDDING_DIM), dtype=np.float32)
    features = np.concatenate(parts)
    if features.shape[1:] != (EMBEDDINGS, EMBEDDING_DIM):
        raise SystemExit(f"streaming feature shape {features.shape} is wrong")
    return features


def compute(paths: list, batch_size: int = 64, seed: int = 0,
            progress_every: int = 2000, noise_path: "Path | None" = None) -> np.ndarray:
    """Feature array of shape (n, 16, 96) for the given WAV paths."""
    from openwakeword.utils import AudioFeatures

    af = AudioFeatures()
    rng = random.Random(seed)
    out, batch, skipped = [], [], 0
    for i, path in enumerate(paths, 1):
        audio = _read_wav(Path(path))
        if audio is None or audio.size == 0:
            skipped += 1
            continue
        batch.append(_room(_place(audio, rng), rng, noise_path))
        if len(batch) >= batch_size:
            out.append(af.embed_clips(np.stack(batch), batch_size=batch_size))
            batch = []
        if i % progress_every == 0:
            print(f"    {i}/{len(paths)}", flush=True)
    if batch:
        out.append(af.embed_clips(np.stack(batch), batch_size=len(batch)))
    if skipped:
        print(f"    skipped {skipped} unreadable clips", flush=True)
    if not out:
        return np.zeros((0, EMBEDDINGS, EMBEDDING_DIM), dtype=np.float32)

    features = np.concatenate(out).astype(np.float32)
    # Hard invariant, not a warning. A wrong second dimension here silently
    # trains a model whose input shape does not match what the runtime feeds
    # it, and the only symptom is a wake word that never fires.
    if features.shape[1:] != (EMBEDDINGS, EMBEDDING_DIM):
        raise SystemExit(f"feature shape {features.shape} != (n, {EMBEDDINGS}, "
                         f"{EMBEDDING_DIM}); clip length is wrong")
    return features


def main() -> int:
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    ap = argparse.ArgumentParser()
    ap.add_argument("--clips", default="clips")
    ap.add_argument("--out", default="features")
    ap.add_argument("--target", required=True)
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--workers", type=int, default=0,
                    help="streaming-path shards; 0 picks cores-1")
    ap.add_argument("--mode", choices=("batch", "streaming", "both"),
                    default="both",
                    help="which feature path to extract. Training uses both: "
                         "streaming so the head matches inference, batch "
                         "because the precomputed negatives were built that "
                         "way and a positives-only path switch would let the "
                         "head separate on the artefact instead of the phrase.")
    ap.add_argument("--noise", type=Path, default=NOISE_PATH,
                    help="room recording laid under every window; hiss only "
                         "when the file is missing")
    args = ap.parse_args()

    clips = Path(args.clips) / args.target
    out = Path(args.out) / args.target
    out.mkdir(parents=True, exist_ok=True)

    groups = {
        "positive_train": sorted(clips.glob("positive_train/*.wav")),
        "positive_test": sorted(clips.glob("positive_test/*.wav")),
        "adversarial": sorted(clips.glob("adversarial/*/*.wav")),
        # The user's own voice and room, from personal.py.
        "positive_real": sorted(clips.glob("positive_real/*.wav")),
        "adversarial_real": sorted(clips.glob("adversarial_real/*.wav")),
    }
    for name, paths in groups.items():
        seed = zlib.crc32(name.encode()) % 10_000  # hash() differs per process
        for mode in ("batch", "streaming"):
            if args.mode not in (mode, "both"):
                continue
            dest = out / (f"{name}.npy" if mode == "batch"
                          else f"{name}.stream.npy")
            if dest.exists():
                print(f"  {name} [{mode}]: exists "
                      f"({np.load(dest, mmap_mode='r').shape})")
                continue
            if not paths:
                print(f"  {name} [{mode}]: no clips")
                continue
            print(f"  {name} [{mode}]: {len(paths)} clips", flush=True)
            if mode == "batch":
                features = compute(paths, batch_size=args.batch_size, seed=seed,
                                   noise_path=args.noise)
            else:
                features = compute_streaming(paths, seed=seed,
                                             workers=args.workers, noise_path=args.noise)
            np.save(dest, features)
            print(f"  {name} [{mode}]: -> {features.shape}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
