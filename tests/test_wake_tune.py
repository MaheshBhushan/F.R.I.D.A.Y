import numpy as np

from friday.voice import wake_tune
from friday.voice.wake_tune import Clip, Setting


def _phrases(peaks: list[tuple[float, float]], gate: float = 0.9) -> Clip:
    """One phrase every 40 frames, scores peaking after the speech.

    `gate` is the VAD score at the frames where the wake score peaks. On a
    quiet speaker it was 0.1-0.4 there, while the phrase start scored 0.6+.
    """
    n = 40 * len(peaks)
    vad = np.zeros(n)
    friday, hey = np.zeros(n), np.zeros(n)
    for k, (f, h) in enumerate(peaks):
        start = 40 * k + 5
        vad[start : start + 5] = 0.9
        vad[start + 5 : start + 10] = gate
        friday[start + 6 : start + 9] = f
        hey[start + 6 : start + 9] = h
    return Clip({False: {"friday": friday, "hey_friday": hey}}, {False: vad})


def _background(friday_peak: float, hey_peak: float) -> Clip:
    n = 600
    friday, hey = np.zeros(n), np.zeros(n)
    friday[100:103] = friday_peak  # a three-frame near-miss in ordinary talk
    hey[300:303] = hey_peak
    return Clip({False: {"friday": friday, "hey_friday": hey}}, {False: np.full(n, 0.8)})


def _current() -> Setting:
    return Setting({"friday": 0.5, "hey_friday": 0.5}, 2, 0.5, False)


def test_utterances_finds_each_phrase_once():
    assert len(_phrases([(0.9, 0.1)] * 5).windows) == 5


def test_search_never_accepts_a_background_wake():
    # hey_friday is noisy on the background (0.7), friday is clean (0.2);
    # every phrase scores 0.8 on friday. The tuned setting must clear 0.7 on
    # hey_friday rather than wake on ordinary talk.
    best = wake_tune.search([_phrases([(0.8, 0.75)] * 10)], _background(0.2, 0.7), _current())
    assert best.false_wakes == 0
    assert best.caught == best.total == 10
    assert best.thresholds["hey_friday"] > 0.7
    assert best.thresholds["friday"] <= 0.8


def test_a_quiet_speaker_is_found_by_a_lower_vad_gate():
    # The default 0.5 gate zeroes every peak, which sits at a VAD of 0.3.
    phrases = [_phrases([(0.9, 0.0)] * 4, gate=0.3)]
    strict = wake_tune.evaluate(phrases, _background(0.0, 0.0), _current())
    best = wake_tune.search(phrases, _background(0.0, 0.0), _current())
    assert strict.caught == 0
    assert best.caught == 4 and best.vad <= 0.2


def test_a_lone_spike_needs_the_debounce():
    phrases = [_phrases([(0.9, 0.0)] * 4)]
    background = _background(0.0, 0.0)
    background.scores[False]["friday"][50] = 0.95  # one frame, never two in a row
    one = Setting({"friday": 0.5, "hey_friday": 0.9}, 1, 0.0, False)
    two = Setting({"friday": 0.5, "hey_friday": 0.9}, 2, 0.0, False)
    assert wake_tune.evaluate(phrases, background, one).false_wakes == 1
    assert wake_tune.evaluate(phrases, background, two).false_wakes == 0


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
