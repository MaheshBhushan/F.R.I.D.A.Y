"""The user's own command-line tools, exposed to the LLM as one tool each.

Configured in `$FRIDAY_HOME/clis.toml` (default `~/.friday/clis.toml`), one
table per CLI:

    [ytmx]
    about = "YouTube Music: play <query>, pause, next, volume 60, like, lyrics"
    risk = "safe_reversible"   # read_only | safe_reversible | machine_modifying
    private = false            # output carries personal data (mail, messages)
    sends = []                 # commands that send or publish as the user
    deny = ["login"]           # first arguments refused: interactive, endless, costly
    timeout = 30               # seconds
    command = "ytmx"           # optional; default is the table name, found on PATH

The tool is named `cli_<name>` and takes `args`, the argument list after the
program name. It never uses a shell. A call with no arguments is refused,
because most of these programs open a TUI or an interactive chat then.

`private` CLIs taint the turn like `read_file`, and their `sends` commands are
exfil sinks: once a turn has read mail or messages, `thd mail send` needs an
explicit approval that FRIDAY_AUTO_APPROVE does not cover, while `thd mail
read` still runs. Text planted in an email therefore cannot make FRIDAY
forward it somewhere within the same request.

Two more sources of tools, both so a request never has to name a CLI:

- `clis.generated.toml` -- every executable the scan found that the hand
  written file does not curate (`python -m friday.scripts.scan_clis`). Hand
  entries win, so a curated `about`, risk or deny list is never overwritten.
- `hints(utterance)` -- registry entries whose words match the request, put
  into the prompt by `brain.ContextAssembler`. `cli_search` and `cli_help`
  cover what the hints miss, without the user naming anything.
"""

from __future__ import annotations

import asyncio
import contextlib
import os
import re
import shutil
import time
import tomllib
from dataclasses import dataclass, field
from pathlib import Path
from typing import Awaitable, Callable

from friday.core.paths import FRIDAY_HOME
from friday.permissions import Risk

CONFIG_PATH = Path(os.environ.get("FRIDAY_CLIS", FRIDAY_HOME / "clis.toml"))
DEFAULT_TIMEOUT = 30.0
MAX_ARGS = 32
MAX_ARG_CHARS = 2000
MAX_OUTPUT_CHARS = 4000
_NAME_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_-]{0,40}$")
_RISKS = {r.value: r for r in (Risk.READ_ONLY, Risk.SAFE_REVERSIBLE, Risk.MACHINE_MODIFYING)}
# bun scripts start with `#!/usr/bin/env bun`; a systemd service's PATH has
# neither directory.
_EXTRA_PATH = (Path.home() / ".bun" / "bin", Path.home() / ".local" / "bin")


@dataclass(frozen=True)
class Cli:
    name: str
    program: str
    about: str
    risk: Risk
    private: bool = False
    # Command prefixes (["mail", "send"]) whose call sends as the user.
    sends: tuple[tuple[str, ...], ...] = ()
    deny: frozenset[str] = field(default_factory=frozenset)
    timeout: float = DEFAULT_TIMEOUT

    @property
    def tool_name(self) -> str:
        return "cli_" + self.name.replace("-", "_")

    def sends_with(self, args: object) -> bool:
        """Whether this call matches one of the `sends` command prefixes."""
        if not isinstance(args, list):
            return bool(self.sends)  # malformed: treat as the riskier case
        return any(args[: len(prefix)] == list(prefix) for prefix in self.sends)


def _search_path() -> str:
    parts = [str(p) for p in _EXTRA_PATH]
    return os.pathsep.join([*parts, os.environ.get("PATH", "")])


def _parse(path: Path) -> list[Cli]:
    try:
        data = tomllib.loads(path.read_text())
    except FileNotFoundError:
        return []
    except (OSError, tomllib.TOMLDecodeError) as exc:
        from friday.core import events

        events.emit("clis", "config unreadable", path=str(path), error=str(exc))
        return []
    clis = []
    for name, entry in data.items():
        if not isinstance(entry, dict) or not _NAME_RE.match(name):
            continue
        risk = _RISKS.get(str(entry.get("risk", "machine_modifying")))
        program = shutil.which(str(entry.get("command", name)), path=_search_path())
        if risk is None or program is None:
            continue
        clis.append(Cli(
            name=name,
            program=program,
            about=str(entry.get("about", "")).strip(),
            risk=risk,
            private=bool(entry.get("private", False)),
            sends=tuple(tuple(str(s).split()) for s in entry.get("sends", ()) if str(s).split()),
            deny=frozenset(str(d) for d in entry.get("deny", ())),
            timeout=float(entry.get("timeout", DEFAULT_TIMEOUT)),
        ))
    return clis


def load(path: Path = CONFIG_PATH) -> list[Cli]:
    """Parse the config. A missing file means no CLI tools; a malformed entry
    or a program that is not installed is skipped, never fatal at startup.

    `clis.generated.toml` (written by `friday.scripts.scan_clis`) is read
    after the hand-written file and only adds names it does not already
    define, so curation always wins over the scan.
    """
    clis = _parse(path)
    seen = {c.name for c in clis}
    clis.extend(c for c in _parse(_generated_path(path)) if c.name not in seen)
    return clis


def _generated_path(path: Path) -> Path:
    return path.with_name(path.stem + ".generated.toml")


# --- discovery --------------------------------------------------------------

# Words that appear in nearly every `about` line and would match everything.
_STOPWORDS = frozenset("""
the and for with from this that your you are was were its into out not can will
tool command list show print run open read write file files name names about
status help usage option options argument arguments default value values
""".split())

_TOKEN_RE = re.compile(r"[a-z0-9]+")
MAX_HINTS = 6
HINT_CHARS = 220
MAX_HELP_CHARS = 2500

# Words a request uses for a tool that its own `--help` never prints. A scan
# can only learn what a program says about itself; "how much disk is free on
# the other box" says disk, not `fleet`. Keyed by CLI name, matched as
# vocabulary in `hints` and `search`.
TRIGGERS: dict[str, tuple[str, ...]] = {
    "fleet": ("disk", "space", "cpu", "ram", "memory", "uptime", "reboot", "ssh",
              "remote", "host", "gpu", "machine", "server", "process", "screenshot"),
    "docshare": ("share", "upload", "link", "file", "publish", "send"),
    "dejavu": ("past", "earlier", "remember", "transcript", "session", "decided",
               "decide", "history", "previous"),
    "inboxkit": ("mail", "inbox", "email", "unread", "gmail"),
    "thd": ("mail", "university", "ilearn", "deadline", "grades"),
    "li": ("linkedin", "recruiter", "post", "connections", "invites"),
    "ytmx": ("music", "song", "play", "album", "playlist", "volume"),
    "meetscribe": ("record", "call", "meeting", "notes", "transcribe"),
    "nebula": ("agent", "codex", "shell", "background", "daemon"),
    "ruddr": ("agent", "delegate", "steer", "codex", "claude"),
    "gm": ("issue", "github", "queue", "bugs"),
    "graveyard": ("issue", "github", "queue", "bugs"),
    "qb": ("torrent", "download", "magnet"),
    "ev": ("disk", "find", "file", "size", "usage"),
    "docshare": ("share", "upload", "link", "file"),
    "papercuts": ("friction", "papercut", "complain"),
    "herdr": ("terminal", "workspace", "tabs", "diff", "review"),
    "kaggle": ("kaggle", "dataset", "competition", "notebook"),
    "pipeline": ("application", "apply", "job", "queue"),
    "jp": ("application", "job", "pipeline"),
    "claude": ("agent", "code", "delegate", "claude"),
    "codex": ("agent", "code", "delegate", "codex"),
    "omp": ("agent", "code", "delegate", "omp"),
    "staticcheck": ("lint", "go", "check"),
    "nyx-feed": ("transcript", "feed", "agent"),
}

_HINT_CACHE: tuple[float, list[Cli]] | None = None
HINT_CACHE_SECONDS = 60.0


def _registry() -> list[Cli]:
    global _HINT_CACHE
    now = time.monotonic()
    if _HINT_CACHE is None or now - _HINT_CACHE[0] > HINT_CACHE_SECONDS:
        _HINT_CACHE = (now, load(CONFIG_PATH))
    return _HINT_CACHE[1]


def _tokens(text: str) -> set[str]:
    return {t for t in _TOKEN_RE.findall(text.lower()) if len(t) > 2 and t not in _STOPWORDS}


def hints(text: str, *, limit: int = MAX_HINTS) -> str:
    """Registry entries whose name or `about` shares vocabulary with `text`.

    Cheap and deterministic on purpose: it runs on the same background task as
    the world-state snapshot, and its only job is to put the right tool names in
    front of the model so the user never has to name a CLI. Scoring is
    name-token hits (weight 3), trigger words (weight 2) over shared `about`
    words (weight 1).
    """
    query = _tokens(text)
    if not query:
        return ""
    trigger_hits: dict[str, int] = {}
    for name, words in TRIGGERS.items():
        hit = len(query & set(words))
        if hit:
            trigger_hits[name] = hit
    scored = []
    for cli in _registry():
        about = _tokens(cli.about)
        name_hits = len(query & _tokens(cli.name.replace("-", " ")))
        score = 3 * name_hits + 2 * trigger_hits.get(cli.name, 0) + len(query & about)
        if score:
            scored.append((score, len(about), cli))
    if not scored:
        return ""
    scored.sort(key=lambda item: (-item[0], item[1], item[2].name))
    lines = []
    budget = HINT_CHARS
    for _score, _len, cli in scored[:limit]:
        summary = " ".join(cli.about.split(";")[0].split()) if cli.about else cli.name
        line = f"- {cli.tool_name}: {summary[:80]}"
        if len(line) + 1 > budget:
            break
        lines.append(line)
        budget -= len(line) + 1
    return "\n".join(lines)


SEARCH_SPEC = {
    "name": "cli_search",
    "description": (
        "Search the user's CLI registry by words from the task, when no "
        "`cli_*` tool obviously fits or you are unsure one exists. Returns tool "
        "names, risk tiers and one-line descriptions; then read usage with "
        "`cli_help` or call the tool."
    ),
    "input_schema": {
        "type": "object",
        "properties": {
            "query": {"type": "string", "description": "What the task needs, in plain words."},
            "limit": {"type": "integer", "minimum": 1, "maximum": 15},
        },
        "required": ["query"],
        "additionalProperties": False,
    },
}

HELP_SPEC = {
    "name": "cli_help",
    "description": (
        "Print a registered CLI's own `--help` output, to learn its subcommands "
        "and flags before calling it. Pass a tool name without the `cli_` prefix."
    ),
    "input_schema": {
        "type": "object",
        "properties": {"name": {"type": "string"}},
        "required": ["name"],
        "additionalProperties": False,
    },
}


async def search(query: str, limit: object = 8) -> str:
    """READ_ONLY. Registry lookup by free words."""
    count = max(1, min(15, int(limit or 8)))
    words = _tokens(str(query))
    rows = []
    for cli in load(CONFIG_PATH):
        hay = (
            _tokens(cli.name.replace("-", " "))
            | _tokens(cli.about)
            | set(TRIGGERS.get(cli.name, ()))
        )
        score = len(words & hay)
        if score:
            rows.append((score, cli))
    if not rows:
        return "[no CLI matches; list what is installed with `command -v`]"
    rows.sort(key=lambda item: (-item[0], item[1].name))
    return "\n".join(
        f"{cli.tool_name}  ({cli.risk.value})  "
        f"{(cli.about.splitlines()[0] if cli.about else cli.name)[:120]}"
        for _score, cli in rows[:count]
    )


async def help(name: str) -> str:  # noqa: A002 - tool arg name
    """READ_ONLY. A CLI's own `--help`, clipped."""
    wanted = str(name).strip()
    cli = next((c for c in load(CONFIG_PATH) if c.name == wanted or c.tool_name == wanted), None)
    if cli is None:
        return f"[no CLI named {wanted!r}; try cli_search]"
    text = await run(cli, ["--help"])
    return text[:MAX_HELP_CHARS]


def spec(cli: Cli) -> dict:
    sends = (
        " Sending is refused in a request that already read mail or messages; "
        "say what was read and let the user ask for the send next."
        if cli.sends else ""
    )
    return {
        "name": cli.tool_name,
        "description": (
            f"Run the user's own `{cli.name}` command-line tool. {cli.about} "
            f"Pass the arguments after `{cli.name}`; `[\"--help\"]` or "
            f"`[\"<command>\", \"--help\"]` shows usage. No shell, no pipes.{sends}"
        ).strip(),
        "input_schema": {
            "type": "object",
            "properties": {
                "args": {
                    "type": "array",
                    "items": {"type": "string"},
                    "description": f"Arguments after `{cli.name}`, one list item per argument.",
                },
            },
            "required": ["args"],
        },
    }


def check_args(cli: Cli, args: object) -> list[str]:
    from friday.permissions import PermissionDenied

    if not isinstance(args, list) or not all(isinstance(a, str) for a in args):
        raise PermissionDenied("args must be a list of strings")
    if not args:
        raise PermissionDenied(
            f"{cli.name} needs a command; with none it opens an interactive UI"
        )
    if len(args) > MAX_ARGS or any(len(a) > MAX_ARG_CHARS or "\0" in a for a in args):
        raise PermissionDenied("arguments too long or malformed")
    asks_help = any(a in ("-h", "--help", "help") for a in args)
    if args[0] in cli.deny and not asks_help:
        raise PermissionDenied(
            f"`{cli.name} {args[0]}` is not available by voice (interactive, "
            "long-running or costly); the user can run it in a terminal"
        )
    return args


def _clip(text: str) -> str:
    if len(text) <= MAX_OUTPUT_CHARS:
        return text
    return text[:MAX_OUTPUT_CHARS] + f"\n...[clipped, {len(text)} chars total]"


def _scope_prefix() -> list[str]:
    """Run in its own transient scope, so a background process the CLI starts
    (the ytmx player daemon, a browser) is not in FRIDAY's cgroup and survives
    FRIDAY restarting. Measured overhead: ~10 ms. `--expand-environment=no`
    because systemd-run otherwise rewrites `$HOME` inside the arguments."""
    runner = shutil.which("systemd-run")
    if runner is None:
        return []
    return [runner, "--user", "--scope", "--quiet", "--collect",
            "--expand-environment=no", "--"]


async def run(cli: Cli, args: list[str]) -> str:
    argv = [*_scope_prefix(), cli.program, *check_args(cli, args)]
    env = {**os.environ, "PATH": _search_path(), "NO_COLOR": "1", "TERM": "dumb"}
    proc = await asyncio.create_subprocess_exec(
        *argv,
        stdin=asyncio.subprocess.DEVNULL,
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.STDOUT,
        env=env,
    )
    try:
        out, _ = await asyncio.wait_for(proc.communicate(), timeout=cli.timeout)
    except TimeoutError:
        await _kill(proc)
        return f"[timed out after {cli.timeout:g}s; `{cli.name} {args[0]}` may need a terminal]"
    except asyncio.CancelledError:
        await _kill(proc)
        raise
    text = _clip(out.decode(errors="replace").strip()) or "(no output)"
    if proc.returncode:
        text += f"\n[exit {proc.returncode}]"
    return text


async def _kill(proc: asyncio.subprocess.Process) -> None:
    with contextlib.suppress(ProcessLookupError):
        proc.kill()
    with contextlib.suppress(Exception):
        await asyncio.wait_for(proc.communicate(), timeout=1.0)


def tool_fn(cli: Cli) -> Callable[..., Awaitable[str]]:
    async def _call(args: list[str]) -> str:
        return await run(cli, args)

    return _call
