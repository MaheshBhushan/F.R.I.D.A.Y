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


def load(path: Path = CONFIG_PATH) -> list[Cli]:
    """Parse the config. A missing file means no CLI tools; a malformed entry
    or a program that is not installed is skipped, never fatal at startup."""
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
