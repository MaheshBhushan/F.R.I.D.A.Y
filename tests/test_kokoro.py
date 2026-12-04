"""Offline tests for the Kokoro transport (no model files needed)."""

from __future__ import annotations

import asyncio
import math

import numpy as np
import pytest

from friday.voice import kokoro, tts


class FakeKokoro:
    def __init__(self, samples: np.ndarray) -> None:
        self.samples = samples
        self.calls: list[tuple[str, dict]] = []

    def create(self, text: str, **kwargs):
        self.calls.append((text, kwargs))
        return self.samples, 24000


def _collect(text: str) -> list[bytes]:
    async def run() -> list[bytes]:
        async with kokoro.KokoroTransport() as transport:
            return [chunk async for chunk in transport.synthesize(text)]

    return asyncio.run(run())


def test_synthesize_yields_resampled_int16_in_chunks(monkeypatch):
    n = 24000  # one second at the native rate
    fake = FakeKokoro(np.full(n, 0.5, dtype=np.float32))
    monkeypatch.setattr(kokoro, "load_model", lambda: fake)

    chunks = _collect("Hello there.")

    pcm = b"".join(chunks)
    assert len(pcm) == math.ceil(n * 2 / 3) * 2  # 16 kHz int16
    assert all(len(c) == tts.CHUNK_BYTES for c in chunks[:-1])
    assert 0 < len(chunks[-1]) <= tts.CHUNK_BYTES
    samples = np.frombuffer(pcm, dtype=np.int16)
    # Steady state (away from filter edges) is the 0.5 DC level.
    assert abs(int(samples[len(samples) // 2]) - round(0.5 * 32767)) < 50
    text, kwargs = fake.calls[0]
    assert text == "Hello there."
    assert kwargs["voice"] == kokoro.VOICE and kwargs["lang"] == "en-us"


@pytest.mark.parametrize(("level", "expected"), [(4.0, 32767), (-4.0, -32768)])
def test_synthesize_clips_to_int16_range(monkeypatch, level, expected):
    loud = np.full(12000, level, dtype=np.float32)
    monkeypatch.setattr(kokoro, "load_model", lambda: FakeKokoro(loud))

    samples = np.frombuffer(b"".join(_collect("Loud.")), dtype=np.int16)

    # Mid-buffer, away from filter edge ringing, every sample sits on the rail.
    mid = samples[len(samples) // 4 : -len(samples) // 4]
    assert (mid == expected).all()


@pytest.mark.parametrize("text", ["", "   ", "\n\t"])
def test_blank_text_yields_nothing(monkeypatch, text):
    fake = FakeKokoro(np.zeros(2400, dtype=np.float32))
    monkeypatch.setattr(kokoro, "load_model", lambda: fake)

    assert _collect(text) == []
    assert fake.calls == []


def test_missing_model_file_names_path_and_download_command(monkeypatch, tmp_path):
    monkeypatch.setattr(kokoro, "KOKORO_DIR", tmp_path)
    monkeypatch.setattr(kokoro, "_model", None)

    with pytest.raises(RuntimeError) as exc:
        kokoro.load_model()

    msg = str(exc.value)
    assert str(tmp_path / kokoro.MODEL_FILE) in msg
    assert "friday.voice.kokoro download" in msg


def test_only_the_opening_clause_of_an_utterance_is_synthesized_alone(monkeypatch):
    fake = FakeKokoro(np.zeros(2400, dtype=np.float32))
    monkeypatch.setattr(kokoro, "load_model", lambda: fake)

    async def speak(*sentences: str) -> None:
        async with kokoro.KokoroTransport() as transport:
            for sentence in sentences:
                async for _ in transport.synthesize(sentence):
                    pass

    asyncio.run(speak("Your build is green, and all four services are up.", "Disk is fine, memory too."))
    asyncio.run(speak("Yes, the build passed."))

    assert [text for text, _ in fake.calls] == [
        "Your build is green,",
        "and all four services are up.",
        "Disk is fine, memory too.",
        "Yes, the build passed.",
    ]
