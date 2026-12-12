import numpy as np

from friday.voice import wake_tune
from friday.voice.wake_tune import Clip


def _phrases(peaks: list[tuple[float, float]]) -> Clip:
    """One phrase every 40 frames: loud for 8 frames, scores peaking after."""
    n = 40 * len(peaks)
    levels = np.full(n, 100.0)
    friday, hey = np.zeros(n), np.zeros(n)
    for k, (f, h) in enumerate(peaks):
        start = 40 * k + 5
        levels[start : start + 8] = 3000.0
        friday[start + 6 : start + 9] = f
        hey[start + 6 : start + 9] = h
    return Clip({"friday": friday, "hey_friday": hey}, levels)


def _background(friday_peak: float, hey_peak: float) -> Clip:
    n = 600
    friday, hey = np.zeros(n), np.zeros(n)
    friday[100:103] = friday_peak  # a three-frame near-miss in ordinary talk
    hey[300:303] = hey_peak
    return Clip({"friday": friday, "hey_friday": hey}, np.full(n, 800.0))


def test_utterances_finds_each_phrase_once():
    clip = _phrases([(0.9, 0.1)] * 5)
    assert len(wake_tune.utterances(clip.levels)) == 5


def test_search_never_accepts_a_background_wake():
    # hey_friday is noisy on the background (0.7), friday is clean (0.2);
    # every phrase scores 0.8 on friday. The tuned setting must clear 0.7 on
    # hey_friday rather than wake on ordinary talk.
    phrases = [_phrases([(0.8, 0.75)] * 10)]
    best = wake_tune.search(phrases, _background(0.2, 0.7), current_hits=2)
    assert best.false_wakes == 0
    assert best.caught == best.total == 10
    assert best.thresholds["hey_friday"] > 0.7
    assert 0.2 < best.thresholds["friday"] <= 0.8


def test_a_lone_spike_needs_the_debounce():
    phrases = [_phrases([(0.9, 0.0)] * 4)]
    background = _background(0.0, 0.0)
    background.scores["friday"][50] = 0.95  # one frame, never two in a row
    assert wake_tune.evaluate(phrases, background, {"friday": 0.5, "hey_friday": 0.9}, 1).false_wakes == 1
    assert wake_tune.evaluate(phrases, background, {"friday": 0.5, "hey_friday": 0.9}, 2).false_wakes == 0


def test_write_env_replaces_its_keys_and_keeps_the_rest(tmp_path):
    env = tmp_path / "env"
    env.write_text("export API_KEY=secret\nexport FRIDAY_WAKE_HITS=2\n# note\n")
    env.chmod(0o600)
    wake_tune.write_env({"FRIDAY_WAKE_HITS": "3", "FRIDAY_WAKE_THRESHOLD": "friday=0.4"}, env)
    assert env.read_text() == (
        "export API_KEY=secret\nexport FRIDAY_WAKE_HITS=3\n# note\n"
        "export FRIDAY_WAKE_THRESHOLD=friday=0.4\n"
    )
    assert env.stat().st_mode & 0o777 == 0o600
