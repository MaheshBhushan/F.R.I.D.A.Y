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
import tomllib
from dataclasses import dataclass, field
from pathlib import Path
from typing import Awaitable, Callable

from friday.core import events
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
    # Found by `scan_clis` rather than written by hand. Generated CLIs share one
    # `cli_run` spec instead of one spec each: 74 specs were ~13k tokens on
    # every reasoning turn.
    generated: bool = False

    @property
    def tool_name(self) -> str:
        return "cli_" + self.name.replace("-", "_")

    @property
    def call(self) -> str:
        """How the model invokes it: its own tool, or the shared dispatcher."""
        return f'cli_run(name="{self.name}")' if self.generated else self.tool_name

    def sends_with(self, args: object) -> bool:
        """Whether this call matches one of the `sends` command prefixes."""
        if not isinstance(args, list):
            return bool(self.sends)  # malformed: treat as the riskier case
        return any(_runs(args, prefix) for prefix in self.sends)


def _runs(args: list, command: tuple[str, ...]) -> bool:
    """Whether `args` invoke `command`, with options allowed before and between
    its words. Which options take a value is unknown, so both readings count."""
    starts = {0}
    for word in command:
        reach: set[int] = set()
        todo = list(starts)
        while todo:
            i = todo.pop()
            if i >= len(args) or i in reach:
                continue
            reach.add(i)
            if str(args[i]).startswith("-"):
                todo += [i + 1, i + 2]
        starts = {i + 1 for i in reach if args[i] == word}
    return bool(starts)


def _search_path() -> str:
    parts = [str(p) for p in _EXTRA_PATH]
    return os.pathsep.join([*parts, os.environ.get("PATH", "")])


def which(program: str) -> str | None:
    """`shutil.which` over the PATH a systemd service is missing."""
    return shutil.which(program, path=_search_path())


def _strings(entry: dict, key: str) -> list[str]:
    value = entry.get(key, [])
    if not isinstance(value, list):
        raise ValueError(f"{key} must be a list")
    return [str(v) for v in value]


def _parse(path: Path, *, generated: bool = False) -> list[Cli]:
    try:
        data = tomllib.loads(path.read_text())
    except FileNotFoundError:
        return []
    except (OSError, tomllib.TOMLDecodeError) as exc:
        events.emit("clis", "config unreadable", path=str(path), error=str(exc))
        return []
    clis = []
    for name, entry in data.items():
        if not isinstance(entry, dict) or not _NAME_RE.match(name):
            continue
        risk = _RISKS.get(str(entry.get("risk", "machine_modifying")))
        program = which(str(entry.get("command", name)))
        if risk is None or program is None:
            continue
        try:
            clis.append(Cli(
                name=name,
                program=program,
                about=str(entry.get("about", "")).strip(),
                risk=risk,
                private=bool(entry.get("private", False)),
                sends=tuple(tuple(s.split()) for s in _strings(entry, "sends") if s.split()),
                deny=frozenset(_strings(entry, "deny")),
                timeout=float(entry.get("timeout", DEFAULT_TIMEOUT)),
                generated=generated,
            ))
        except (TypeError, ValueError) as exc:
            events.emit("clis", "entry skipped", name=name, error=str(exc))
    return clis


def load(path: Path = CONFIG_PATH) -> list[Cli]:
    """Parse the config. A missing file means no CLI tools; a malformed entry
    or a program that is not installed is skipped, never fatal at startup.

    `clis.generated.toml` (written by `friday.scripts.scan_clis`) is read
    after the hand-written file and only adds programs it does not already
    define -- by name *and* by resolved path, so an alias of a curated program
    (`graveyard` for `gm`) cannot run around the curated deny list.
    """
    clis = _parse(path)
    names = {c.name for c in clis}
    programs = {os.path.realpath(c.program) for c in clis}
    for cli in _parse(_generated_path(path), generated=True):
        real = os.path.realpath(cli.program)
        if cli.name not in names and real not in programs:
            clis.append(cli)
            names.add(cli.name)
            programs.add(real)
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
HINT_CHARS = 420
# The best match shows its usage lines too, so the model calls `fleet ls`
# instead of spending rounds guessing `fleet status`, `fleet list`, ...
TOP_HINT_CHARS = 220
OTHER_HINT_CHARS = 70

# Words a request uses for a tool that its own `--help` never prints. A scan
# can only learn what a program says about itself; "how much disk is free on
# the other box" says disk, not `fleet`. Keyed by CLI name, matched as
# vocabulary in `hints` and `search`.
# Words are matched after stopword filtering, so "file" and two-letter words
# would never fire. Past-work questions go to `recall_history`, not a CLI.
TRIGGERS: dict[str, tuple[str, ...]] = {
    "fleet": ("disk", "space", "cpu", "ram", "memory", "uptime", "reboot", "ssh",
              "remote", "host", "gpu", "machine", "server", "process", "screenshot"),
    "docshare": ("share", "upload", "link", "publish", "send"),
    "inboxkit": ("mail", "inbox", "email", "unread", "gmail"),
    "thd": ("mail", "university", "ilearn", "deadline", "grades"),
    "li": ("linkedin", "recruiter", "post", "connections", "invites"),
    "ytmx": ("music", "song", "play", "album", "playlist", "volume"),
    "meetscribe": ("record", "call", "meeting", "notes", "transcribe"),
    "nebula": ("agent", "codex", "shell", "background", "daemon"),
    "ruddr": ("agent", "delegate", "steer", "codex", "claude"),
    "gm": ("issue", "github", "queue", "bugs"),
    "qb": ("torrent", "download", "magnet"),
    "ev": ("disk", "find", "size", "usage"),
    "papercuts": ("friction", "papercut", "complain"),
    "herdr": ("terminal", "workspace", "tabs", "diff"),
    "kaggle": ("kaggle", "dataset", "competition", "notebook"),
    "pipeline": ("application", "apply", "job", "queue"),
    "jp": ("application", "job", "pipeline"),
    "claude": ("agent", "code", "delegate", "claude"),
    "codex": ("agent", "code", "delegate", "codex"),
    "omp": ("agent", "code", "delegate", "omp"),
    "staticcheck": ("lint", "golang"),
    "nyx-feed": ("transcript", "feed", "agent"),
}


@dataclass(frozen=True)
class _Entry:
    cli: Cli
    words: frozenset[str]  # name + about + trigger vocabulary
    name_words: frozenset[str]
    trigger_words: frozenset[str]


_REGISTRY: tuple[_Entry, ...] | None = None


def _fold(token: str) -> str:
    """Plural to singular, so "limits" meets `claude-limits` and "hosts" meets
    the `host` trigger. Deliberately crude: only a trailing single s."""
    if len(token) > 4 and token.endswith("s") and not token.endswith("ss"):
        return token[:-1]
    return token


def _tokens(text: str) -> set[str]:
    return {
        _fold(t) for t in _TOKEN_RE.findall(text.lower())
        if len(t) > 2 and t not in _STOPWORDS
    }


def registry() -> tuple[_Entry, ...]:
    """Loaded CLIs with their match vocabulary: one snapshot per process.

    The tool table (`friday.tools.TOOLS`, `RISK`) is built from this same
    snapshot at import, so a hint never names a CLI that `execute` would then
    refuse as unknown. A re-scan takes effect on restart, like `clis.toml`.
    """
    global _REGISTRY
    if _REGISTRY is None:
        entries = []
        for cli in load(CONFIG_PATH):
            name_words = frozenset(_tokens(cli.name.replace("-", " ")))
            trigger_words = frozenset(_tokens(" ".join(TRIGGERS.get(cli.name, ()))))
            words = name_words | _tokens(cli.about) | trigger_words
            entries.append(_Entry(cli, frozenset(words), name_words, trigger_words))
        _REGISTRY = tuple(entries)
    return _REGISTRY


def find(name: str) -> Cli | None:
    """A loaded CLI by name or tool name."""
    wanted = name.strip()
    return next(
        (e.cli for e in registry() if wanted in (e.cli.name, e.cli.tool_name)), None
    )


def _summary(cli: Cli, width: int) -> str:
    return (" ".join(cli.about.split(";")[0].split()) if cli.about else cli.name)[:width]


def hints(text: str, *, limit: int = MAX_HINTS) -> str:
    """Registry entries whose words match `text`, written as the call to make.

    Cheap and deterministic on purpose: it runs on the same background task as
    the world-state snapshot, and its only job is to put the right tool in
    front of the model so the user never has to name a CLI. Scoring is
    name-token hits (weight 3), trigger words (weight 2), other shared words (1).
    """
    query = _tokens(text)
    if not query:
        return ""
    scored = []
    for entry in registry():
        shared = query & entry.words
        if not shared:
            continue
        score = (
            len(shared) + 2 * len(query & entry.name_words) + len(query & entry.trigger_words)
        )
        scored.append((-score, len(entry.words), entry.cli.name, entry.cli))
    scored.sort()
    lines = []
    budget = HINT_CHARS
    for rank, (*_, cli) in enumerate(scored[:limit]):
        detail = (
            " ".join(cli.about.split())[:TOP_HINT_CHARS] if rank == 0
            else _summary(cli, OTHER_HINT_CHARS)
        )
        line = f"- {cli.call}: {detail}"
        if len(line) + 1 > budget:
            break
        lines.append(line)
        budget -= len(line) + 1
    return "\n".join(lines)


SEARCH_SPEC = {
    "name": "cli_search",
    "description": (
        "Search the user's command-line tools by words from the task, when no "
        "tool obviously fits. Returns how to call each one, its risk tier and "
        "one line of what it does; read usage with `cli_help` before guessing "
        "at arguments."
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
    "description": "Print a CLI's own `--help`, to learn its subcommands and flags.",
    "input_schema": {
        "type": "object",
        "properties": {"name": {"type": "string", "description": "CLI name, e.g. fleet"}},
        "required": ["name"],
        "additionalProperties": False,
    },
}

RUN_SPEC = {
    "name": "cli_run",
    "description": (
        "Run one of the user's other command-line tools: the ones `cli_search` "
        "and the likely-tools list show as cli_run(name=...). Same rules as the "
        "cli_* tools: arguments after the program name, no shell, no pipes."
    ),
    "input_schema": {
        "type": "object",
        "properties": {
            "name": {"type": "string", "description": "CLI name, e.g. fleet"},
            "args": {"type": "array", "items": {"type": "string"}},
        },
        "required": ["name", "args"],
        "additionalProperties": False,
    },
}


# Tools whose call names another CLI; `tools.execute` resolves them first.
DISPATCHERS = frozenset({"cli_run", "cli_help"})


def resolve(tool: str, arguments: dict) -> tuple[str, dict]:
    """Rewrite a dispatcher call into the real `cli_<name>` call.

    Done before authorization, so risk tier, `sends` escalation and taint all
    key on the actual program. `cli_help` gets the same treatment: plenty of
    programs ignore `--help` and simply run, so reading usage is gated exactly
    like running the program.
    """
    from friday.permissions import PermissionDenied

    cli = find(str(arguments.get("name", "")))
    if cli is None:
        raise PermissionDenied(f"no CLI named {arguments.get('name')!r}; try cli_search")
    args = ["--help"] if tool == "cli_help" else arguments.get("args")
    return cli.tool_name, {"args": args}


async def search(query: str, limit: object = 8) -> str:
    """READ_ONLY. Registry lookup by free words."""
    count = max(1, min(15, int(limit or 8)))
    words = _tokens(str(query))
    rows = sorted(
        (-len(words & e.words), e.cli.name, e.cli) for e in registry() if words & e.words
    )
    if not rows:
        return "[no CLI matches]"
    return "\n".join(
        f"{cli.call}  ({cli.risk.value})  {_summary(cli, 120)}" for *_, cli in rows[:count]
    )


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
    asks_help = "-h" in args or "--help" in args or args[1:] == ["help"]
    denied = next((d for d in sorted(cli.deny) if _runs(args, (d,))), None)
    if denied and not asks_help:
        raise PermissionDenied(
            f"`{cli.name} {denied}` is not available by voice (interactive, "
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
