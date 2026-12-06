"""YouTube Music handling: spoken player commands, ducking around voice turns,
and keeping the music paused when the user paused it."""

from __future__ import annotations

import asyncio

import pytest
from test_loop import _build, _final

from friday import music, router
from friday.permissions import Risk
from friday.tools import clis


@pytest.fixture
def ytmx(monkeypatch):
    fake = clis.Cli(name="ytmx", program="/bin/true", about="", risk=Risk.SAFE_REVERSIBLE)
    monkeypatch.setattr(music, "cli", lambda: fake)
    return fake


class Player:
    """Stands in for the ytmx daemon: records commands, tracks pause state."""

    def __init__(self, playing: bool) -> None:
        self.paused = not playing
        self.commands: list[tuple[str, ...]] = []

    async def status(self):
        return music.NowPlaying("Arz Kiya Hai", "Anuv Jain", self.paused, 10.0, 295.0, 40.0)

    async def run(self, *args: str) -> str:
        self.commands.append(args)
        if args[0] in ("pause", "stop"):
            self.paused = True
        elif args[0] in ("resume", "play", "next"):
            self.paused = False
        return "ok"


@pytest.fixture
def player(monkeypatch, ytmx):
    fake = Player(playing=True)
    monkeypatch.setattr(music, "status", fake.status)
    monkeypatch.setattr(music, "run", fake.run)
    return fake


@pytest.mark.parametrize(("said", "args"), [
    ("pause the music", ("pause",)),
    ("Hey Friday, could you pause the music please", ("pause",)),
    ("stop the music", ("pause",)),
    ("next song", ("next",)),
    ("skip this", ("next",)),
    ("go back", ("prev",)),
    ("turn it up", ("volume", "+10")),
    ("set the volume to 40", ("volume", "40")),
    ("what is this song", ("status",)),
    ("play some music man", ("play",)),
    ("play my liked songs", ("play", "LM")),
    ("like this song", ("like",)),
])
def test_spoken_player_commands_route_to_ytmx_without_the_llm(ytmx, said, args):
    decision = router.classify(said)
    assert decision.tier is router.Tier.REFLEX
    assert router.dispatch_tier1(decision) == router.MUSIC_PREFIX + " ".join(args)


@pytest.mark.parametrize("said", ["play arz kiya hai", "pause the dev server", "stop", "boss"])
def test_other_requests_are_not_player_reflexes(ytmx, said):
    assert not (router.classify(said).matched or "").startswith(router.MUSIC_PREFIX)


def test_no_ytmx_means_no_player_reflexes():
    assert music.match("pause the music") is None


def test_a_voice_turn_pauses_the_music_and_resumes_it_afterwards(tmp_path, player):
    lp, detector, _, _ = _build(tmp_path, transcript_events=[_final("summarize my pull requests")])
    turn = asyncio.run(lp.handle_detection(detector.start()))

    assert turn.tier == "reasoning"
    assert player.commands == [("pause",), ("resume",)]
    assert player.paused is False


def test_pause_the_music_keeps_it_paused(tmp_path, player):
    lp, detector, played, _ = _build(tmp_path, transcript_events=[_final("pause the music")])
    turn = asyncio.run(lp.handle_detection(detector.start()))

    assert turn.tier == "reflex" and turn.music_hold
    assert player.paused is True
    assert ("resume",) not in player.commands
    assert lp._llm.round == 0


def test_bare_stop_while_friday_is_silent_keeps_the_music_paused(tmp_path, player):
    lp, detector, _, _ = _build(tmp_path, transcript_events=[_final("stop")])
    asyncio.run(lp.handle_detection(detector.start()))

    assert player.paused is True
    assert ("resume",) not in player.commands


def test_next_song_plays_on_after_the_turn(tmp_path, player):
    lp, detector, _, _ = _build(tmp_path, transcript_events=[_final("next song")])
    asyncio.run(lp.handle_detection(detector.start()))

    assert ("next",) in player.commands
    assert player.paused is False


def test_whats_playing_is_answered_from_the_player(tmp_path, player):
    lp, detector, _, _ = _build(tmp_path, transcript_events=[_final("what's playing")])
    turn = asyncio.run(lp.handle_detection(detector.start()))

    assert turn.reply == "This is Arz Kiya Hai by Anuv Jain."
    assert lp._llm.round == 0


def test_a_ytmx_pause_tool_call_holds_the_music(ytmx):
    assert music.holds(ytmx.tool_name, {"args": ["pause"]})
    assert not music.holds(ytmx.tool_name, {"args": ["play", "lofi"]})
    assert not music.holds("cli_thd", {"args": ["pause"]})
