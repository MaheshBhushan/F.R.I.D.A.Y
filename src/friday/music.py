"""YouTube Music (ytmx) awareness for the voice loop.

Three jobs, all through the `ytmx` entry in `~/.friday/clis.toml`:

* **Ducking.** A voice turn pauses the music while the user speaks and FRIDAY
  answers, then resumes it. The song in the microphone is what turned "pause
  the music" into "spouse a music" and "boss", which then played songs with
  those names.
* **Reflexes.** Pause, resume, next, previous, volume, like and "what's
  playing" run at once, without the LLM.
* **Context.** The world state names the song, so the LLM can read an unclear
  command as a player control.

Without a `ytmx` entry every function here is a no-op.
"""

from __future__ import annotations

import functools
import json
import re
import subprocess
from dataclasses import dataclass

from friday.tools import clis

STATUS_TIMEOUT_S = 1.5

# Commands that leave the music stopped on purpose: after one of these a
# ducked song must not be resumed.
HOLD_COMMANDS = frozenset({"pause", "stop", "quit", "toggle"})


@dataclass(frozen=True)
class NowPlaying:
    title: str
    artist: str
    paused: bool
    position: float
    duration: float
    volume: float

    def describe(self) -> str:
        state = "paused" if self.paused else "playing"
        by = f" by {self.artist}" if self.artist else ""
        return f"{state} {self.title}{by} ({_clock(self.position)}/{_clock(self.duration)}, vol {self.volume:.0f})"


def _clock(seconds: float) -> str:
    seconds = int(seconds or 0)
    return f"{seconds // 60}:{seconds % 60:02d}"


@functools.cache
def cli() -> clis.Cli | None:
    return next((c for c in clis.load() if c.name == "ytmx"), None)


def status_argv() -> list[str] | None:
    """argv for `ytmx status --json`, which only asks the running player."""
    ytmx = cli()
    return [ytmx.program, "status", "--json"] if ytmx else None


def parse_status(text: str | None) -> NowPlaying | None:
    """The player state from `ytmx status --json`, or None if nothing is loaded."""
    try:
        data = json.loads(text or "")
    except json.JSONDecodeError:
        return None
    current = data.get("current") if isinstance(data, dict) else None
    if not isinstance(current, dict) or not current.get("title"):
        return None
    return NowPlaying(
        title=str(current["title"]),
        artist=str(current.get("subtitle") or "").split(" • ")[0].strip(),
        paused=bool(data.get("paused")),
        position=float(data.get("position") or 0),
        duration=float(data.get("duration") or 0),
        volume=float(data.get("volume") or 0),
    )


def read_status() -> NowPlaying | None:
    """Blocking status read (~30 ms); run it off the event loop."""
    argv = status_argv()
    if argv is None:
        return None
    try:
        out = subprocess.run(argv, capture_output=True, text=True, timeout=STATUS_TIMEOUT_S, check=False)
    except (OSError, subprocess.SubprocessError):
        return None
    return parse_status(out.stdout) if out.returncode == 0 else None


async def status() -> NowPlaying | None:
    import asyncio

    return await asyncio.to_thread(read_status)


async def run(*args: str) -> str:
    """Run one ytmx command the same way the `cli_ytmx` tool does."""
    ytmx = cli()
    if ytmx is None:
        return "YouTube Music is not set up."
    return await clis.run(ytmx, list(args))


# --- reflexes ---------------------------------------------------------------

_FILLER = r"(?:(?:hey )?friday[, ]*)?(?:(?:can|could|would) you |please )?"
_TAIL = r"(?: please| now| friday| man| bro| dude| buddy| yaar)*"
_THE = r"(?:the |my |this |that )?"
_MUSIC = r"(?:music|song|track|playback|player|it|youtube music)"


def _phrase(body: str) -> re.Pattern:
    return re.compile(rf"^{_FILLER}(?:{body}){_TAIL}$")


# Ordered: first match wins. Each maps to the ytmx arguments to run, or to a
# special action ("status" speaks what is playing, "play" resumes or starts the
# user's liked songs).
_REFLEXES: tuple[tuple[re.Pattern, tuple[str, ...]], ...] = (
    (_phrase(rf"(?:pause|stop|hold) {_THE}{_MUSIC}|pause"), ("pause",)),
    (_phrase(rf"(?:resume|unpause|continue) {_THE}{_MUSIC}|resume|unpause"), ("resume",)),
    (_phrase(r"play my liked (?:songs|music)|play (?:my )?liked songs"), ("play", "LM")),
    (_phrase(r"(?:play|put on) (?:some |my )?(?:music|songs|something)"), ("play",)),
    (_phrase(rf"(?:next|skip)(?: {_THE}(?:song|track|one|it))?|play the next (?:song|track)|skip (?:this|it)"),
     ("next",)),
    (_phrase(r"(?:previous|last|go back)(?: (?:song|track|one))?|play the (?:previous|last) (?:song|track)"),
     ("prev",)),
    (_phrase(rf"(?:turn (?:it|{_THE}(?:music|volume)) up|volume up|louder|increase {_THE}volume)"),
     ("volume", "+10")),
    (_phrase(rf"(?:turn (?:it|{_THE}(?:music|volume)) down|volume down|quieter|softer|"
             rf"lower {_THE}volume|decrease {_THE}volume)"),
     ("volume", "-10")),
    (_phrase(rf"(?:like|i like|love|i love) (?:this|this song|this track|it|{_THE}song)"), ("like",)),
    (_phrase(rf"(?:dislike|i don't like|i hate) (?:this|this song|this track|it|{_THE}song)"), ("dislike",)),
    (_phrase(r"shuffle(?: (?:the|my) queue| it)?"), ("shuffle",)),
    (_phrase(r"what's (?:this|playing|this song|the song|that song)(?: called)?|"
             r"which song is (?:this|playing)|what song is (?:this|playing)|who's (?:singing|this)|"
             r"who is (?:singing|this)"),
     ("status",)),
)
_VOLUME_RE = _phrase(r"(?:set )?(?:the )?volume (?:to |at )?(\d{1,3})(?: percent| %)?")


def match(text: str) -> tuple[str, ...] | None:
    """ytmx arguments for a spoken player command, or None. `text` is the
    router's normalised transcript; commas and dashes are ignored."""
    if cli() is None:
        return None
    text = re.sub(r"[^\w\s']", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    volume = _VOLUME_RE.match(text)
    if volume:
        return ("volume", str(min(int(volume.group(1)), 100)))
    for pattern, args in _REFLEXES:
        if pattern.match(text):
            return args
    return None


def holds(tool: str, arguments: dict) -> bool:
    """Whether a tool call stopped the music on purpose (so ducking must not
    resume it)."""
    ytmx = cli()
    if ytmx is None or tool != ytmx.tool_name:
        return False
    args = arguments.get("args") or [""]
    return isinstance(args, list) and str(args[0]) in HOLD_COMMANDS


async def perform(args: tuple[str, ...], *, ducked: bool = False) -> str | None:
    """Run a matched reflex. Returns text to speak, or None for a plain ack.
    `ducked` means this turn paused the music itself, so "paused" is not news."""
    if args == ("status",):
        now = await status()
        if now is None:
            return "Nothing is playing."
        by = f" by {now.artist}" if now.artist else ""
        lead = "Paused on" if now.paused and not ducked else "This is"
        return f"{lead} {now.title}{by}."
    if args == ("play",):
        now = await status()
        if now is not None and now.paused:
            out = await run("resume")
        else:
            out = await run("play", "LM")
            if "[exit" not in out:
                await run("shuffle")
        return _failure(out)
    return _failure(await run(*args))


def _failure(out: str) -> str | None:
    """A short spoken line when ytmx reported an error, else None."""
    if "[exit" not in out and "timed out" not in out:
        return None
    first = out.splitlines()[0] if out else "YouTube Music did not answer."
    return first[:160]
