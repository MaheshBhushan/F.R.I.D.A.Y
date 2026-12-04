"""Local Kokoro-82M ONNX text-to-speech (CPU), a free replacement for Aura.

`KokoroTransport` implements `tts.SynthesisTransport`: one `synthesize(text)`
call per sentence, yielding linear16 mono PCM at `tts.SAMPLE_RATE` (16 kHz).
Kokoro natively produces 24 kHz float32, resampled here with a 2/3 polyphase
filter.

The model (~90-330 MB) is loaded once per process and shared by every
transport instance, because `loop.build_live()` builds a new transport per
utterance. Call `warm()` at daemon start so the first spoken sentence does not
pay ONNX session warmup.

Setup / smoke test:
    python -m friday.voice.kokoro download
    python -m friday.voice.kokoro say "Hello there." [--wav out.wav]

Env: FRIDAY_KOKORO_DIR (default ~/.friday/kokoro), FRIDAY_KOKORO_MODEL,
FRIDAY_KOKORO_VOICE (default af_heart).
"""

from __future__ import annotations

import argparse
import asyncio
import os
import re
import threading
import time
from collections.abc import AsyncIterator
from pathlib import Path

import numpy as np
from scipy.signal import resample_poly

from friday.core.paths import FRIDAY_HOME
from friday.voice import tts

RELEASE_URL = "https://github.com/thewh1teagle/kokoro-onnx/releases/download/model-files-v1.1"
VOICES_FILE = "voices-v1.0.bin"
# fp32 benchmarked fastest on the 8-core dev CPU (RTF ~0.46 vs fp16 ~0.55 and
# int8 ~2.5 on onnxruntime CPU). Override with FRIDAY_KOKORO_MODEL.
DEFAULT_MODEL = "kokoro-v1.0.onnx"

KOKORO_DIR = Path(os.environ.get("FRIDAY_KOKORO_DIR") or FRIDAY_HOME / "kokoro").expanduser()
MODEL_FILE = os.environ.get("FRIDAY_KOKORO_MODEL", "").strip() or DEFAULT_MODEL
VOICE = os.environ.get("FRIDAY_KOKORO_VOICE", "").strip() or "af_heart"
SPEED = 1.0
LANG = "en-us"

_NATIVE_RATE = 24000  # Kokoro output rate; resample_poly(2, 3) -> 16 kHz
assert tts.SAMPLE_RATE * 3 == _NATIVE_RATE * 2

_model = None
_model_lock = threading.Lock()


def _fetch_command() -> str:
    return "uv run python -m friday.voice.kokoro download"


def _missing(directory: Path) -> list[Path]:
    return [p for p in (directory / MODEL_FILE, directory / VOICES_FILE) if not p.is_file()]


def load_model():
    """Return the process-wide `Kokoro` instance, loading it on first use.

    Thread-safe: concurrent first calls load once.
    """
    global _model
    with _model_lock:
        if _model is None:
            missing = _missing(KOKORO_DIR)
            if missing:
                names = ", ".join(str(p) for p in missing)
                raise RuntimeError(
                    f"Kokoro model file(s) missing: {names}. Fetch them with: {_fetch_command()}"
                )
            from kokoro_onnx import Kokoro

            _model = Kokoro(str(KOKORO_DIR / MODEL_FILE), str(KOKORO_DIR / VOICES_FILE))
        return _model


def download(dest: Path | str | None = None) -> list[Path]:
    """Fetch any missing model files into `dest` (default KOKORO_DIR).

    Each file streams to `<name>.part` and is renamed only when complete, so an
    interrupted download never leaves a truncated model that looks valid.
    Returns the paths that were downloaded.
    """
    import httpx

    directory = Path(dest) if dest is not None else KOKORO_DIR
    directory.mkdir(parents=True, exist_ok=True)
    fetched: list[Path] = []
    for name in (MODEL_FILE, VOICES_FILE):
        target = directory / name
        if target.is_file():
            continue
        part = directory / (name + ".part")
        url = f"{RELEASE_URL}/{name}"
        print(f"downloading {url}", flush=True)
        with httpx.stream("GET", url, follow_redirects=True, timeout=60.0) as resp:
            resp.raise_for_status()
            with open(part, "wb") as fh:
                for block in resp.iter_bytes(1 << 20):
                    fh.write(block)
        part.rename(target)
        fetched.append(target)
    return fetched


def _create(text: str) -> np.ndarray:
    """Blocking synth: float32 samples at 24 kHz. Run in a worker thread."""
    samples, rate = load_model().create(text, voice=VOICE, speed=SPEED, lang=LANG)
    if rate != _NATIVE_RATE:
        raise RuntimeError(f"unexpected Kokoro sample rate {rate}, expected {_NATIVE_RATE}")
    return np.asarray(samples, dtype=np.float32)


def to_pcm16(samples: np.ndarray) -> bytes:
    """float32 24 kHz in [-1, 1] -> int16 16 kHz bytes (clipped)."""
    resampled = resample_poly(samples, 2, 3)
    return np.clip(resampled * 32767.0, -32768, 32767).astype(np.int16).tobytes()


def warm() -> None:
    """Load the model and run one tiny synthesis (blocking; call off-loop)."""
    _create("Ready.")


# Kokoro renders its whole input before returning (RTF ~0.4 on the dev CPU),
# so a 20-word opening sentence holds first audio for ~3 s. The first clause
# of an utterance is therefore synthesized on its own; later text is not
# split, since a clause break costs a little prosody and only the opening
# waits on it.
_CLAUSE_BREAK = re.compile(r"(?<=[,;:])\s+")
_MIN_CLAUSE_WORDS = 3


def _pieces(text: str, first: bool) -> list[str]:
    if first:
        head, *rest = _CLAUSE_BREAK.split(text, maxsplit=1)
        if rest and len(head.split()) >= _MIN_CLAUSE_WORDS:
            return [head, rest[0]]
    return [text]


class KokoroTransport:
    """`SynthesisTransport` backed by the local Kokoro model. One instance
    serves one utterance, so it knows which sentence opens it."""

    def __init__(self) -> None:
        self._first = True

    async def __aenter__(self) -> KokoroTransport:
        await asyncio.to_thread(load_model)
        return self

    async def __aexit__(self, *exc) -> None:
        return None

    async def synthesize(self, text: str) -> AsyncIterator[bytes]:
        if not text.strip():
            return
        pieces = _pieces(text, self._first)
        self._first = False
        for piece in pieces:
            pcm = await asyncio.to_thread(lambda p=piece: to_pcm16(_create(p)))
            for i in range(0, len(pcm), tts.CHUNK_BYTES):
                yield pcm[i : i + tts.CHUNK_BYTES]


def _say(text: str, wav: str | None) -> int:
    t0 = time.perf_counter()
    load_model()
    print(f"model={MODEL_FILE} voice={VOICE} load={time.perf_counter() - t0:.2f}s")
    pcm = b""
    for label in ("cold", "warm"):
        t0 = time.perf_counter()
        samples = _create(text)
        dt = time.perf_counter() - t0
        audio_s = len(samples) / _NATIVE_RATE
        print(
            f"{label}: first-audio={dt * 1000:.0f}ms audio={audio_s:.2f}s RTF={dt / audio_s:.3f}"
        )
        pcm = to_pcm16(samples)
    if wav:
        import wave

        with wave.open(wav, "wb") as w:
            w.setnchannels(1)
            w.setsampwidth(2)
            w.setframerate(tts.SAMPLE_RATE)
            w.writeframes(pcm)
        print(f"wrote {wav}")
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m friday.voice.kokoro")
    sub = parser.add_subparsers(dest="cmd", required=True)
    sub.add_parser("download", help="fetch missing model files into FRIDAY_KOKORO_DIR")
    say = sub.add_parser("say", help="synthesize text and print latency / RTF")
    say.add_argument("text")
    say.add_argument("--wav", help="also write the 16 kHz result to this wav file")
    args = parser.parse_args(argv)
    if args.cmd == "download":
        fetched = download()
        print("downloaded: " + (", ".join(map(str, fetched)) or "nothing (already present)"))
        return 0
    try:
        return _say(args.text, args.wav)
    except RuntimeError as e:
        print(e)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
