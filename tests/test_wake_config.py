"""The wake model is configurable because the only two pretrained models are
"alexa" and "hey_jarvis" -- neither of which is "friday"."""


import numpy as np

from friday.voice import wake


def test_default_model_is_alexa(monkeypatch):
    monkeypatch.delenv("FRIDAY_WAKE_MODEL", raising=False)
    assert wake.default_models() == ("alexa",)


def test_env_overrides_the_model(monkeypatch):
    monkeypatch.setenv("FRIDAY_WAKE_MODEL", "hey_jarvis")
    assert wake.default_models() == ("hey_jarvis",)


def test_env_accepts_several_models(monkeypatch):
    monkeypatch.setenv("FRIDAY_WAKE_MODEL", "alexa, hey_jarvis")
    assert wake.default_models() == ("alexa", "hey_jarvis")


def test_blank_env_falls_back_to_the_default(monkeypatch):
    # An empty or whitespace-only value is a user who unset it badly, not a
    # request for zero wake models -- which would make her permanently deaf.
    monkeypatch.setenv("FRIDAY_WAKE_MODEL", "   ")
    assert wake.default_models() == ("alexa",)


def test_detector_reports_the_models_it_loaded(monkeypatch):
    monkeypatch.setenv("FRIDAY_WAKE_MODEL", "hey_jarvis")
    detector = wake.WakeWordDetector()
    assert detector.model_names == ("hey_jarvis",)


def test_explicit_argument_beats_the_env(monkeypatch):
    monkeypatch.setenv("FRIDAY_WAKE_MODEL", "hey_jarvis")
    detector = wake.WakeWordDetector(model_names=("alexa",))
    assert detector.model_names == ("alexa",)


# ------------------------------------------- custom trained models

def test_a_bundled_name_is_passed_through_untouched():
    # openwakeword resolves its own names against its bundled resources; if we
    # rewrote those into paths, "alexa" would stop working.
    assert wake.resolve_models(("alexa",)) == ("alexa",)


def test_an_unknown_name_is_passed_through_not_swallowed():
    # A typo must fail loudly inside Model(), not be silently dropped here --
    # a dropped name means zero wake models, i.e. permanently deaf.
    assert wake.resolve_models(("nonexistent_xyz",)) == ("nonexistent_xyz",)


def test_a_local_model_becomes_a_path(tmp_path, monkeypatch):
    monkeypatch.setattr(wake, "MODELS_DIR", tmp_path)
    (tmp_path / "friday.onnx").write_bytes(b"stub")
    assert wake.resolve_models(("friday",)) == (str(tmp_path / "friday.onnx"),)


def test_an_explicit_path_is_honoured(monkeypatch, tmp_path):
    # Lets a freshly trained model be A/B'd before it is installed.
    monkeypatch.setattr(wake, "MODELS_DIR", tmp_path)
    assert wake.resolve_models(("/tmp/x/hey_friday.onnx",)) == ("/tmp/x/hey_friday.onnx",)


def test_mixed_local_and_bundled_resolve_independently(tmp_path, monkeypatch):
    monkeypatch.setattr(wake, "MODELS_DIR", tmp_path)
    (tmp_path / "friday.onnx").write_bytes(b"stub")
    assert wake.resolve_models(("friday", "alexa")) == (
        str(tmp_path / "friday.onnx"), "alexa")


def test_available_models_lists_local_only(tmp_path, monkeypatch):
    monkeypatch.setattr(wake, "MODELS_DIR", tmp_path)
    (tmp_path / "friday.onnx").write_bytes(b"stub")
    (tmp_path / "hey_friday.onnx").write_bytes(b"stub")
    (tmp_path / "notes.txt").write_text("ignored")
    assert wake.available_models() == ("friday", "hey_friday")


def test_available_models_is_empty_when_dir_absent(tmp_path, monkeypatch):
    monkeypatch.setattr(wake, "MODELS_DIR", tmp_path / "nope")
    assert wake.available_models() == ()


def test_detector_reports_friendly_names_not_paths(monkeypatch):
    # The log line and `friday hear` header show these; a 90-char absolute path
    # on an NTFS mount with spaces in it makes both unreadable.
    monkeypatch.setenv("FRIDAY_WAKE_MODEL", "hey_jarvis")
    assert wake.WakeWordDetector().model_names == ("hey_jarvis",)


def test_raw_buffer_is_right_sized():
    """openWakeWord keeps 10s of raw audio (160,000 Python ints) but only ever
    reads the newest ~1,760 samples, re-materialising the whole deque every
    80ms frame. Profiled, that single line was 25% of the daemon's idle CPU.
    We shrink it in __init__; this guards the shrink against an upstream
    rename silently restoring the cost."""
    from friday.voice.wake import RAW_BUFFER_SECONDS, SAMPLE_RATE, WakeWordDetector

    detector = WakeWordDetector()
    buffer = detector._model.preprocessor.raw_data_buffer
    assert buffer.maxlen == int(SAMPLE_RATE * RAW_BUFFER_SECONDS)

    # Must still comfortably exceed the widest slice openwakeword takes
    # (n_samples + 160*3 for an 80ms frame), or we would corrupt detection.
    assert buffer.maxlen > 1280 + 160 * 3


# ------------------------------------- false-accept filters (VAD + debounce)

def test_vad_gate_is_on_by_default_and_can_be_disabled_by_env(monkeypatch):
    monkeypatch.delenv("FRIDAY_WAKE_VAD", raising=False)
    assert wake._model_options(None, None)["vad_threshold"] == wake.DEFAULT_VAD
    monkeypatch.setenv("FRIDAY_WAKE_VAD", "0")
    assert "vad_threshold" not in wake._model_options(None, None)


def test_explicit_arguments_beat_the_env(monkeypatch):
    monkeypatch.setenv("FRIDAY_WAKE_VAD", "0")
    assert wake._model_options(0.8, None)["vad_threshold"] == 0.8


def test_speex_stays_off_without_the_wheel(monkeypatch):
    monkeypatch.delenv("FRIDAY_WAKE_SPEEX", raising=False)
    monkeypatch.setattr(wake, "_speex_available", lambda: False)
    assert "enable_speex_noise_suppression" not in wake._model_options(None, None)
    monkeypatch.setenv("FRIDAY_WAKE_SPEEX", "1")
    assert wake._model_options(None, None)["enable_speex_noise_suppression"] is True


def test_speex_zero_forces_it_off_even_with_the_wheel(monkeypatch):
    monkeypatch.setattr(wake, "_speex_available", lambda: True)
    monkeypatch.setenv("FRIDAY_WAKE_SPEEX", "0")
    assert "enable_speex_noise_suppression" not in wake._model_options(None, None)


def test_hits_env_is_clamped_to_at_least_one(monkeypatch):
    monkeypatch.setenv("FRIDAY_WAKE_HITS", "0")
    detector = wake.WakeWordDetector()
    assert detector.min_hits == 1
    monkeypatch.setenv("FRIDAY_WAKE_HITS", "3")
    assert wake.WakeWordDetector().min_hits == 3


class _Scripted:
    """Model stand-in: one score per predicted frame."""

    preprocessor = None

    def __init__(self, scores: list[float]) -> None:
        self.scores = scores

    def predict(self, frame):  # noqa: ARG002 - frame size is irrelevant here
        return {"alexa": self.scores.pop(0) if self.scores else 0.0}


def _detector(scores: list[float], min_hits: int) -> wake.WakeWordDetector:
    detector = wake.WakeWordDetector(min_hits=min_hits, vad_threshold=0)
    detector._model = _Scripted(scores)
    detector.warmup_chunks = 0
    return detector


def test_a_single_high_frame_does_not_fire_at_two_hits():
    detector = _detector([0.9, 0.2, 0.9, 0.9], min_hits=2)
    fired = [bool(detector.detect_chunk(b"\0" * wake.CHUNK_SAMPLES * 2)) for _ in range(4)]
    # frame 0: hit 1, frame 1: miss-reset, frame 2: hit 1, frame 3: hit 2 -> fires
    assert fired == [False, False, False, True]


def test_one_hit_still_fires_on_the_first_high_frame():
    detector = _detector([0.9], min_hits=1)
    assert detector.detect_chunk(b"\0" * wake.CHUNK_SAMPLES * 2) is not None


def test_threshold_env_takes_a_default_and_per_model_values(monkeypatch):
    monkeypatch.setenv("FRIDAY_WAKE_THRESHOLD", "0.4, hey_friday=0.75, junk=x, friday=2")
    assert wake.thresholds_from_env(0.5) == (0.4, {"hey_friday": 0.75, "friday": 0.99})
    monkeypatch.delenv("FRIDAY_WAKE_THRESHOLD")
    assert wake.thresholds_from_env(0.5) == (0.5, {})


class _TwoModels:
    preprocessor = None

    def predict(self, frame):  # noqa: ARG002
        return {"friday": 0.45, "hey_friday": 0.6}


def test_each_model_is_held_to_its_own_threshold(monkeypatch):
    monkeypatch.setenv("FRIDAY_WAKE_THRESHOLD", "friday=0.4,hey_friday=0.9")
    detector = wake.WakeWordDetector(min_hits=1, vad_threshold=0)
    detector._model = _TwoModels()
    detector.warmup_chunks = 0
    detection = detector.detect_chunk(b"\0" * wake.CHUNK_SAMPLES * 2)
    # hey_friday scores higher but is under its own bar; friday is over its.
    assert detection is not None and detection.model == "friday"
    monkeypatch.setenv("FRIDAY_WAKE_THRESHOLD", "friday=0.5,hey_friday=0.9")
    strict = wake.WakeWordDetector(min_hits=1, vad_threshold=0)
    strict._model = _TwoModels()
    strict.warmup_chunks = 0
    assert strict.detect_chunk(b"\0" * wake.CHUNK_SAMPLES * 2) is None


def test_an_explicit_threshold_beats_the_env(monkeypatch):
    monkeypatch.setenv("FRIDAY_WAKE_THRESHOLD", "friday=0.2")
    detector = wake.WakeWordDetector(threshold=0.7)
    assert detector.threshold_for("friday") == 0.7


def test_deferred_inference_scores_like_stock_openwakeword(monkeypatch):
    """Skipping gated frames must not change one score, before or after speech."""
    rng = np.random.default_rng(0)
    noise = rng.normal(0, 60, 40 * wake.CHUNK_SAMPLES).astype(np.int16).tobytes()
    speech = b"".join(wake._iter_wav_chunks(wake.TEST_WAV))
    audio = np.frombuffer(noise + speech + noise + speech + noise, dtype=np.int16)

    def run() -> tuple[list[float], int]:
        np.random.seed(0)  # openwakeword primes its feature buffer with random audio
        model = wake.WakeWordDetector(model_names=("alexa",), vad_threshold=0.5, speex=False)._model
        embedded = 0
        session = model.preprocessor.embedding_model
        real = session.run

        def counted(*args):
            nonlocal embedded
            embedded += 1
            return real(*args)

        monkeypatch.setattr(session, "run", counted)
        frames = audio.reshape(-1, wake.CHUNK_SAMPLES)
        return [float(model.predict(f)["alexa"]) for f in frames], embedded

    deferred, few = run()
    monkeypatch.setattr(wake, "_defer_gated_inference", lambda *_: None)
    stock, every = run()

    assert deferred == stock
    assert max(stock) > 0.5
    assert every == len(stock)
    assert few < every * 0.6
