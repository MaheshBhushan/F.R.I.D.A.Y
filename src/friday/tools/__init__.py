"""The tool surface FRIDAY exposes to the LLM.

Every tool here has a tier in `friday.permissions.RISK`, the single
allowlist; a tool registered here without one is refused as destructive.
`TOOL_SPECS` is the Anthropic tool-definition list (stable ordering -- it is
part of the cached prefix, so the order must not vary between turns).

Execution goes through `execute()`, which authorizes first, then runs. Tool
arguments are sanitised inside each tool by `friday.tools.sanitize`.
"""

from __future__ import annotations

import asyncio
import contextlib
import os
import re
import shlex
import shutil
import signal
from dataclasses import dataclass, field
from pathlib import Path
from typing import Awaitable, Callable, Optional

from friday import agents as coding_agents
from friday.core.shell import login_shell
from friday.permissions import RISK, ApprovalCallback, PermissionDenied, Risk, authorize
from friday.tools.sanitize import safe_argv, safe_path
# Imported as a module, not `from ... import screenshot`: the function
# would shadow the `friday.tools.screenshot` submodule attribute.
from friday.tools import screenshot as _screenshot
from friday.tools.websearch import web_search
from friday.tools.forecast import SPEC as FORECAST_SPEC, query_forecast
from friday.tools import outlook as _outlook
from friday.tools import memory_tools as _memory_tools
from friday.tools import clis as _clis

# Tools whose results carry local file content into the conversation, and
# tools that send conversation content to a third party. Once a turn has used
# a source, the sinks stop auto-executing (see `execute(tainted=...)`).
# `recall_history` returns other agents' transcripts and wiki pages, which can
# hold text pasted from mail or web pages, so it is a source too.
TAINT_SOURCES = frozenset({"read_file", "read_outlook_mail", "recall_history"})
# run_command can do anything a terminal can, network included.
EXFIL_SINKS = frozenset({"web_search", "screenshot", "run_command"})

_UNIT_RE = re.compile(r"^[A-Za-z0-9_.@-]{1,128}$")

MAX_OUTPUT_CHARS = 4000
COMMAND_TIMEOUT = 5.0


def _clip(text: str) -> str:
    if len(text) <= MAX_OUTPUT_CHARS:
        return text
    return text[:MAX_OUTPUT_CHARS] + f"\n...[clipped, {len(text)} chars total]"


async def _run(argv: list[str], timeout: float = COMMAND_TIMEOUT) -> str:
    proc = await asyncio.create_subprocess_exec(
        *argv,
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.STDOUT,
    )
    try:
        out, _ = await asyncio.wait_for(proc.communicate(), timeout=timeout)
    except asyncio.CancelledError:
        proc.kill()
        with contextlib.suppress(TimeoutError):
            await asyncio.wait_for(proc.communicate(), timeout=1.0)
        raise
    except TimeoutError:
        proc.kill()
        return f"[timed out after {timeout}s]"
    return _clip(out.decode(errors="replace"))


# --- tool implementations ----------------------------------------------------


async def read_file(path: str, max_lines: int = 200) -> str:
    """READ_ONLY. Read a text file, confined to the readable roots."""
    resolved = safe_path(path)
    if not resolved.is_file():
        return f"[not a readable file: {path}]"
    lines = []
    with resolved.open("r", encoding="utf-8", errors="replace") as f:
        for i, line in enumerate(f):
            if i >= max_lines:
                lines.append(f"...[truncated at {max_lines} lines]")
                break
            lines.append(line.rstrip("\n"))
    return _clip("\n".join(lines))


async def list_processes(name: Optional[str] = None) -> str:
    """READ_ONLY. Inspect running processes, optionally filtered by name."""
    argv = ["ps", "-eo", "pid,pcpu,pmem,etime,comm,args", "--sort=-pcpu"]
    out = await _run(argv)
    if not name:
        return _clip("\n".join(out.splitlines()[:40]))
    header, *rows = out.splitlines()
    hits = [r for r in rows if name.lower() in r.lower()]
    return _clip("\n".join([header, *hits[:40]]))


async def read_log(unit: Optional[str] = None, lines: int = 50) -> str:
    """READ_ONLY. Tail a systemd journal unit, or the user journal."""
    lines = max(1, min(int(lines), 200))
    argv = ["journalctl", "--no-pager", "-n", str(lines)]
    if unit:
        if not _UNIT_RE.match(unit):
            raise PermissionDenied(f"refused: implausible unit name {unit!r}")
        argv += ["-u", unit]
    return await _run(argv)


async def run_readonly_command(command: str) -> str:
    """READ_ONLY. Run one allowlisted, non-mutating command with shell=False."""
    return await _run(safe_argv(command))


RUN_COMMAND_TIMEOUT_S = 120
RUN_COMMAND_MAX_TIMEOUT_S = 600


async def run_command(command: str, cwd: Optional[str] = None, timeout: int = RUN_COMMAND_TIMEOUT_S) -> str:
    """DESTRUCTIVE. Run any shell command as the user, as their terminal would.

    The login shell gives it the user's PATH; pipes, redirection and `&&` work.
    It starts its own process group, so a timeout ends every child too.
    """
    timeout = max(1, min(int(timeout), RUN_COMMAND_MAX_TIMEOUT_S))
    directory = os.path.expanduser(cwd) if cwd else str(Path.home())
    if not os.path.isdir(directory):
        raise ValueError(f"no such directory: {directory}")
    proc = await asyncio.create_subprocess_exec(
        login_shell(), "-lc", command,
        cwd=directory,
        stdin=asyncio.subprocess.DEVNULL,
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.STDOUT,
        start_new_session=True,
        env={**os.environ, "TERM": "dumb", "NO_COLOR": "1", "GIT_TERMINAL_PROMPT": "0"},
    )
    try:
        out, _ = await asyncio.wait_for(proc.communicate(), timeout=timeout)
    except (TimeoutError, asyncio.CancelledError) as exc:
        with contextlib.suppress(ProcessLookupError):
            os.killpg(proc.pid, signal.SIGKILL)
        with contextlib.suppress(TimeoutError):
            await asyncio.wait_for(proc.wait(), timeout=1.0)
        if isinstance(exc, asyncio.CancelledError):
            raise
        return f"[timed out after {timeout}s and was killed]"
    text = out.decode("utf-8", "replace").strip()
    return _clip(f"exit {proc.returncode}\n{text}" if text else f"exit {proc.returncode}")


# open_app auto-executes (SAFE_REVERSIBLE), so it launches only programs that
# an installed .desktop entry presents as a graphical app. Anything else --
# power/session control, shells, interpreters, arbitrary binaries on PATH --
# is refused. The denylist stays as a second layer for odd .desktop entries.
OPEN_APP_DENIED = frozenset({
    "reboot", "poweroff", "halt", "shutdown", "systemctl", "loginctl",
    "init", "telinit", "kexec", "suspend", "hibernate", "zzz",
    "xdg-screensaver", "pkill", "killall", "kill", "sudo", "doas", "su",
    "pkexec", "rm", "dd", "mkfs", "wipefs", "sh", "bash", "zsh", "fish",
    "dash", "python", "python3", "node", "bun", "perl", "ruby", "env",
})


def _application_dirs() -> list[Path]:
    data_home = os.environ.get("XDG_DATA_HOME") or str(Path.home() / ".local" / "share")
    data_dirs = os.environ.get("XDG_DATA_DIRS") or "/usr/local/share:/usr/share"
    return [Path(d) / "applications" for d in [data_home, *data_dirs.split(":")] if d]


def _parse_desktop_entry(path: Path) -> Optional[str]:
    """The Exec program of a launchable, visible, non-terminal Application entry."""
    fields: dict[str, str] = {}
    in_entry = False
    try:
        text = path.read_text(encoding="utf-8", errors="replace")
    except OSError:
        return None
    for line in text.splitlines():
        line = line.strip()
        if line.startswith("["):
            in_entry = line == "[Desktop Entry]"
            continue
        if in_entry and "=" in line:
            key, _, value = line.partition("=")
            fields.setdefault(key.strip(), value.strip())
    if fields.get("Type") != "Application" or not fields.get("Exec"):
        return None
    if any(fields.get(k, "").lower() == "true" for k in ("NoDisplay", "Hidden", "Terminal")):
        return None
    try:
        argv = shlex.split(fields["Exec"])
    except ValueError:
        return None
    argv = [a for a in argv if "=" not in a or a.startswith("/")]
    if argv and Path(argv[0]).name == "env":
        argv = argv[1:]
    return argv[0] if argv else None


def desktop_apps() -> dict[str, str]:
    """Map launchable names (desktop-file id and program name) to the program."""
    apps: dict[str, str] = {}
    for appdir in reversed(_application_dirs()):  # earlier XDG dirs win
        if not appdir.is_dir():
            continue
        for entry in appdir.rglob("*.desktop"):
            program = _parse_desktop_entry(entry)
            if program is None:
                continue
            apps[entry.stem] = program
            apps[Path(program).name] = program
    return apps


async def open_app(app: str) -> str:
    """SAFE_REVERSIBLE. Launch a desktop app (closing it undoes this)."""
    if "/" in app or any(c in app for c in ";&|`$()<>\n"):
        raise PermissionDenied(f"refused: unsafe app name {app!r}")
    program = (await asyncio.to_thread(desktop_apps)).get(app)
    if program is None:
        raise PermissionDenied(f"refused: {app!r} is not an installed desktop app")
    name = Path(program).name
    if name in OPEN_APP_DENIED or name.startswith(("systemd-", "mkfs.")):
        raise PermissionDenied(f"refused: {app!r} is not a reversible desktop app")
    binary = program if Path(program).is_absolute() else shutil.which(program)
    if binary is None or not os.access(binary, os.X_OK):
        return f"[no such app on PATH: {app}]"
    await asyncio.create_subprocess_exec(
        binary,
        stdout=asyncio.subprocess.DEVNULL,
        stderr=asyncio.subprocess.DEVNULL,
        start_new_session=True,
    )
    return f"launched {app}"


async def install_package(package: str) -> str:
    """MACHINE_MODIFYING. Install a system package."""
    name = package
    if not name.replace("-", "").replace("_", "").replace("+", "").isalnum():
        raise PermissionDenied(f"refused: implausible package name {package!r}")
    return await _run(["sudo", "-n", "pacman", "-S", "--noconfirm", name], timeout=300.0)


async def delete_path(path: str) -> str:
    """DESTRUCTIVE. Delete a file."""
    resolved = safe_path(path)
    if resolved.is_dir():
        raise PermissionDenied(f"refused: {path!r} is a directory")
    os.remove(resolved)
    return f"deleted {resolved}"


async def delegate_coding_agent(command: str, cwd: str, label: str = "task") -> str:
    """MACHINE_MODIFYING. Spawn a coding agent in a new tmux session."""
    try:
        argv = shlex.split(command)
    except ValueError as exc:
        raise PermissionDenied(f"refused: unparseable command {command!r} ({exc})")
    if not argv:
        raise PermissionDenied("refused: empty command")
    session = await asyncio.to_thread(coding_agents.spawn, argv, cwd, label)
    return f"spawned {session}"


async def check_agent_status(session: str) -> str:
    """READ_ONLY. Capture a friday-owned agent session's pane and classify it."""
    result = await asyncio.to_thread(coding_agents.poll, session)
    return _clip(
        f"session={result['session']} status={result['status']} "
        f"since_change={result['since_change_secs']}s\n" + "\n".join(result["tail"])
    )


async def stop_coding_agent(session: str) -> str:
    """DESTRUCTIVE. Kill a friday-owned agent session."""
    await asyncio.to_thread(coding_agents.stop, session)
    return f"stopped {session}"


# --- registry ---------------------------------------------------------------

TOOLS: dict[str, Callable[..., Awaitable[str]]] = {
    "read_file": read_file,
    "list_processes": list_processes,
    "read_log": read_log,
    "run_readonly_command": run_readonly_command,
    "run_command": run_command,
    "open_app": open_app,
    "install_package": install_package,
    "delete_path": delete_path,
    "delegate_coding_agent": delegate_coding_agent,
    "check_agent_status": check_agent_status,
    "stop_coding_agent": stop_coding_agent,
    "web_search": web_search,
    "screenshot": _screenshot.screenshot,
    "query_forecast": query_forecast,
    "read_outlook_calendar": _outlook.read_outlook_calendar,
    "read_outlook_mail": _outlook.read_outlook_mail,
    "remember": _memory_tools.remember,
    "recall": _memory_tools.recall,
    "forget": _memory_tools.forget,
    "recall_history": _memory_tools.recall_history,
}

# Order is load-bearing: `tools` is rendered before `system` and sits inside
# the cached prefix, so this list must be byte-stable across turns.
TOOL_SPECS: list[dict] = [
    {
        "name": "read_file",
        "description": "Read a text file from disk. Confined to ~/Documents, "
        "~/Downloads, ~/Desktop, ~/notes, ~/projects, ~/code, ~/src, ~/workspace, "
        "FRIDAY_READ_ROOTS, /var/log, /proc, /sys and /tmp; hidden files and "
        "credential files are refused.",
        "input_schema": {
            "type": "object",
            "properties": {
                "path": {
                    "type": "string",
                    "description": "Absolute or ~-relative path.",
                },
                "max_lines": {"type": "integer", "description": "Max lines to read."},
            },
            "required": ["path"],
        },
    },
    {
        "name": "list_processes",
        "description": "List running processes sorted by CPU, optionally filtered by name.",
        "input_schema": {
            "type": "object",
            "properties": {"name": {"type": "string", "description": "Substring filter."}},
        },
    },
    {
        "name": "read_log",
        "description": "Tail the systemd journal, optionally for one unit.",
        "input_schema": {
            "type": "object",
            "properties": {
                "unit": {"type": "string", "description": "systemd unit name."},
                "lines": {
                    "type": "integer",
                    "description": "How many lines (max 200).",
                },
            },
        },
    },
    {
        "name": "run_readonly_command",
        "description": "Run one read-only shell command (ls, ps, df, free, uptime, "
        "uname, git status/log/diff, systemctl status, ...). No pipes, "
        "redirection, or command substitution.",
        "input_schema": {
            "type": "object",
            "properties": {"command": {"type": "string"}},
            "required": ["command"],
        },
    },
    {
        "name": "run_command",
        "description": "Run any shell command on this machine as the user, in their "
        "login shell: pipes, redirection, &&, sudo -n, git push, gh, systemctl --user, "
        "package managers. Returns the exit code and output. Use it for anything the "
        "other tools cannot do. For multi-step coding work in a repository, "
        "delegate_coding_agent is better.",
        "input_schema": {
            "type": "object",
            "properties": {
                "command": {"type": "string"},
                "cwd": {
                    "type": "string",
                    "description": "Working directory, default home.",
                },
                "timeout": {
                    "type": "integer",
                    "description": f"Seconds, default {RUN_COMMAND_TIMEOUT_S}, "
                    f"max {RUN_COMMAND_MAX_TIMEOUT_S}.",
                },
            },
            "required": ["command"],
        },
    },
    {
        "name": "open_app",
        "description": "Launch an installed desktop application (one with a "
        ".desktop entry) by its program name or desktop-file id.",
        "input_schema": {
            "type": "object",
            "properties": {"app": {"type": "string"}},
            "required": ["app"],
        },
    },
    {
        "name": "install_package",
        "description": "Install a system package.",
        "input_schema": {
            "type": "object",
            "properties": {"package": {"type": "string"}},
            "required": ["package"],
        },
    },
    {
        "name": "delete_path",
        "description": "Delete a file.",
        "input_schema": {
            "type": "object",
            "properties": {"path": {"type": "string"}},
            "required": ["path"],
        },
    },
    {
        "name": "delegate_coding_agent",
        "description": "Spawn a coding agent (e.g. `claude`, `codex`) in a new tmux "
        "session and hand it a task command. The user can `tmux -L friday attach -t "
        "<session>` at any time to watch or take over.",
        "input_schema": {
            "type": "object",
            "properties": {
                "command": {
                    "type": "string",
                    "description": "Command + args to run in the pane.",
                },
                "cwd": {
                    "type": "string",
                    "description": "Working directory for the agent.",
                },
                "label": {
                    "type": "string",
                    "description": "Short label used in the session name.",
                },
            },
            "required": ["command", "cwd"],
        },
    },
    {
        "name": "check_agent_status",
        "description": "Capture a friday-owned coding-agent tmux session's pane and "
        "classify it as running, idle, or waiting for approval.",
        "input_schema": {
            "type": "object",
            "properties": {"session": {"type": "string"}},
            "required": ["session"],
        },
    },
    {
        "name": "stop_coding_agent",
        "description": "Kill a friday-owned coding-agent tmux session.",
        "input_schema": {
            "type": "object",
            "properties": {"session": {"type": "string"}},
            "required": ["session"],
        },
    },
    {
        "name": "web_search",
        "description": "Search the web via Exa and get back a short ranked list of "
        "titles, URLs and snippets. Refuses queries that look like "
        "credentials or local data rather than a search phrase.",
        "input_schema": {
            "type": "object",
            "properties": {
                "query": {"type": "string", "description": "The search phrase."},
                "num_results": {
                    "type": "integer",
                    "description": "How many results (max 10).",
                },
            },
            "required": ["query"],
        },
    },
    _screenshot.SPEC,
    FORECAST_SPEC,
    _outlook.CALENDAR_SPEC,
    _outlook.MAIL_SPEC,
    _memory_tools.REMEMBER_SPEC,
    _memory_tools.RECALL_SPEC,
    _memory_tools.FORGET_SPEC,
    _memory_tools.HISTORY_SPEC,
]

# The user's own CLIs ($FRIDAY_HOME/clis.toml), appended after the built-ins
# so those keep their place in the cached prefix. Each gets its risk tier from
# the config; one that reads mail or messages taints the turn, and its
# configured sending commands are sinks that taint escalates.
#
# Every CLI is executable and tiered, but only hand-written ones get a spec of
# their own. Scanned ones are reached through `cli_run` (and read through
# `cli_help`), which `execute` rewrites into the real `cli_<name>` call before
# authorizing it. Built from the same snapshot as the hints.
USER_CLIS = [entry.cli for entry in _clis.registry()]
_CLI_BY_TOOL = {c.tool_name: c for c in USER_CLIS}
for _cli in USER_CLIS:
    TOOLS[_cli.tool_name] = _clis.tool_fn(_cli)
    RISK[_cli.tool_name] = _cli.risk
    if not _cli.generated:
        TOOL_SPECS.append(_clis.spec(_cli))

# Discovery last: these names are stable, the entries above are not.
TOOLS["cli_search"] = _clis.search
TOOL_SPECS.extend((_clis.SEARCH_SPEC, _clis.HELP_SPEC, _clis.RUN_SPEC))
TAINT_SOURCES = TAINT_SOURCES | {c.tool_name for c in USER_CLIS if c.private}

# Writes that outlive the turn. After a taint source they need approval, or
# text planted in an email could become a "fact" recalled on every later turn.
PERSISTENT_SINKS = frozenset({"remember", "forget"})


def is_exfil(name: str, arguments: dict) -> bool:
    """Whether this call can carry the turn's content off the machine.

    A hand-written CLI is a sink only on its configured `sends` commands. A
    scanned one has no such list, and many can reach the network (`fleet
    exec`, agent CLIs), so any of them that is not read-only counts.
    """
    cli = _CLI_BY_TOOL.get(name)
    if cli is not None:
        if cli.generated:
            return cli.risk is not Risk.READ_ONLY
        return cli.sends_with(arguments.get("args"))
    return name in EXFIL_SINKS


@dataclass
class ToolOutcome:
    """Result of one gated tool call, shaped for a tool_result block."""

    tool_use_id: str
    name: str
    # A string, or a list of content blocks (text/image) for tools whose
    # result is not text -- `screenshot` returns an image block.
    content: "str | list[dict]"
    is_error: bool = False
    # The call's arguments, for callers that act on what a tool did (the voice
    # loop keeps music paused after `ytmx pause`). Not sent to the model.
    arguments: dict = field(default_factory=dict)

    def to_result_block(self) -> dict:
        return {
            "type": "tool_result",
            "tool_use_id": self.tool_use_id,
            "content": self.content,
            "is_error": self.is_error,
        }


async def execute(
    tool_use_id: str,
    name: str,
    arguments: dict,
    *,
    approve: Optional[ApprovalCallback] = None,
    registry: Optional[dict[str, Callable[..., Awaitable["str | list[dict]"]]]] = None,
    tainted: bool = False,
) -> ToolOutcome:
    """Authorize, then run, one tool call. Denials and tool errors both come
    back as `is_error` outcomes so the model can see and recover from them --
    a denial is never silently dropped.

    `tainted` means this turn already read local file content or private
    messages. Calls that send data off the machine (`is_exfil`) then need
    approval, so text planted in a file or an email cannot quietly ship it out
    through a search query, a screenshot or a reply."""
    registry = TOOLS if registry is None else registry
    try:
        if name in _clis.DISPATCHERS:
            name, arguments = _clis.resolve(name, arguments)
        escalate = tainted and (is_exfil(name, arguments) or name in PERSISTENT_SINKS)
        await authorize(name, arguments, approve, force_approval=escalate)
        fn = registry.get(name)
        if fn is None:
            raise PermissionDenied(f"unrecognised tool {name!r}: no implementation")
        content = await fn(**arguments)
    except PermissionDenied as exc:
        return ToolOutcome(tool_use_id, name, f"DENIED: {exc}", is_error=True)
    except TypeError as exc:
        return ToolOutcome(tool_use_id, name, f"BAD ARGUMENTS: {exc}", is_error=True)
    except Exception as exc:  # tool failures are data, not crashes
        return ToolOutcome(tool_use_id, name, f"ERROR: {type(exc).__name__}: {exc}", is_error=True)
    # `name` is the resolved tool, so taint and music checks see the program
    # that ran rather than the dispatcher.
    return ToolOutcome(tool_use_id, name, content, arguments=dict(arguments))
