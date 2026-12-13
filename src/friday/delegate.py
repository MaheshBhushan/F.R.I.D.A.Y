"""Decide that a request is a coding job, and pick the agent to run it.

The model can already call `delegate_coding_agent`, but that costs a reasoning
round and the model has to be talked into it. This module decides *before* the
model: a turn that reads like real work ("fix the retry loop in vektordb",
"refactor the wake word detector") starts a Claude Code or an OMP session in
the right checkout, instead of being answered in one paragraph by the voice
model and forgotten. Everything else still goes to the brain.

Routing is deliberately dumb and explainable. A request is delegated when it
starts with a work verb and names a checkout the map knows, or when it says to
delegate in so many words ("hand this off to claude"). A question never is,
whatever words it contains. `plan()` returns a reason so a wrong route can be
read back out of the log instead of guessed at.

Checkouts come from `~/.friday/projects.toml`:

    [vektordb]
    path = "/home/me/code/vektordb"
    words = ["vektordb", "hnsw", "vector db"]
"""

from __future__ import annotations

import contextlib
import os
import re
import tomllib
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

from friday import agents
from friday.core.paths import FRIDAY_HOME, PROJECT_ROOT

# Called with each settled session's summary (agent, project, session, status,
# summary). The gateway forwards it, so work started from the phone reports
# back to the phone.
DONE_SUBSCRIBERS: list[Callable[[dict], None]] = []


CONFIG_PATH = Path(os.environ.get("FRIDAY_PROJECTS", FRIDAY_HOME / "projects.toml"))
DISABLE_ENV = "FRIDAY_DELEGATE"

# Agents this may start, by name as they are installed. The task text is the
# last argument; both read the instruction from argv in a tmux pane.
# Nobody can click a permission prompt in a tmux pane, so both start already
# unlocked: FRIDAY runs in the user's own checkouts and a mid-task stall is
# worse than a wide approval. `FRIDAY_DELEGATE_SAFE=1` drops the flag.
AGENTS: dict[str, tuple[str, ...]] = {
    "claude": ("claude", "--dangerously-skip-permissions"),
    "omp": ("omp", "--auto-approve"),
}
SAFE_ENV = "FRIDAY_DELEGATE_SAFE"

# First launch in a checkout asks to trust the folder; the cursor starts on
# "No, exit", so the task would be swallowed without an answer.
_TRUST_PROMPT = re.compile(r"(trust this folder|trust the files)", re.IGNORECASE)
_CREDENTIALS = Path.home() / ".claude" / ".credentials.json"

_AGENT_WORDS = {name: re.compile(rf"\b{name}\b", re.IGNORECASE) for name in AGENTS}
# Asking for delegation in so many words. Naming an agent alone is not one:
# "check my claude limits" is a lookup.
_DELEGATE_RE = re.compile(
    r"\b(delegate|hand (this|it) (off|over)"
    r"|(start|spin up|open) (a |an )?(new )?(claude|omp|agent|coding) (session|agent)"
    r"|(get|have|ask|tell) (claude|omp) to)\b",
    re.IGNORECASE,
)
_QUESTION_RE = re.compile(
    r"^(did|do|does|is|are|was|were|what|what's|whats|how|why|when|where|who|"
    r"which|should|have|has|can i|could i)\b",
    re.IGNORECASE,
)
# A work verb that *leads* the request, after optional politeness. Verbs that
# double as nouns or lookups (port, profile, review, build status) are left out.
_WORK_RE = re.compile(
    r"^(?:(?:please|now|then|ok(?:ay)?|so|and|hey|friday|go|can you|could you|"
    r"would you|i need you to|i want you to)[\s,]+)*"
    r"(implement|refactor|debug|root[- ]cause|fix|migrate|rewrite|"
    r"write (?:the |a |some )?tests?|add (?:a |the |some )?tests?|build|benchmark|"
    r"figure out why|track down)\b",
    re.IGNORECASE,
)
MIN_WORDS = 4
MAX_TASK_CHARS = 2000

DEFAULT_PROJECTS: dict[str, dict] = {
    "friday": {
        "path": str(PROJECT_ROOT),
        "words": ["friday", "wake word", "voice loop"],
    },
}


@dataclass(frozen=True)
class Delegation:
    agent: str
    cwd: str
    task: str
    reason: str

    @property
    def argv(self) -> tuple[str, ...]:
        base = AGENTS[self.agent]
        return (*(base[:1] if safe_mode() else base), self.prompt)

    @property
    def prompt(self) -> str:
        return (
            f"You are working in {self.cwd}. This task came in by voice, so it is "
            f"terse: expand it sensibly from the repo instead of asking. Work to a "
            f"green test run and commit when it is green.\n\nTask: {self.task}"
        )


def disabled() -> bool:
    return os.environ.get(DISABLE_ENV, "1").strip() == "0"


_PROJECTS: tuple[float, dict[str, dict]] | None = None


def _projects() -> dict[str, dict]:
    """The checkout map, re-read only when `projects.toml` changes."""
    global _PROJECTS
    try:
        mtime = CONFIG_PATH.stat().st_mtime
    except OSError:
        mtime = -1.0
    if _PROJECTS is not None and _PROJECTS[0] == mtime:
        return _PROJECTS[1]
    projects = {name: dict(entry) for name, entry in DEFAULT_PROJECTS.items()}
    try:
        data = tomllib.loads(CONFIG_PATH.read_text())
    except (OSError, tomllib.TOMLDecodeError):
        data = {}
    for name, entry in data.items():
        if isinstance(entry, dict) and str(entry.get("path", "")).strip():
            projects[name] = {
                "path": str(entry["path"]).strip(),
                "words": [str(w).lower() for w in entry.get("words", [])],
            }
    _PROJECTS = (mtime, projects)
    return projects


def _match_project(text: str, projects: dict[str, dict]) -> tuple[str, str] | None:
    """(name, path) for the project whose name or words appear in `text`."""
    lowered = text.lower()
    best: tuple[int, str, str] | None = None
    for name, entry in projects.items():
        path = entry["path"]
        if not Path(path).is_dir():
            continue
        words = [name.lower(), *entry.get("words", [])]
        hits = [w for w in words if w and re.search(rf"\b{re.escape(w)}\b", lowered)]
        if not hits:
            continue
        score = max(len(w) for w in hits)
        if best is None or score > best[0]:
            best = (score, name, path)
    return (best[1], best[2]) if best else None


def _agent(text: str) -> str:
    named = [name for name, pattern in _AGENT_WORDS.items() if pattern.search(text)]
    if len(named) == 1:
        return named[0]
    override = os.environ.get("FRIDAY_DELEGATE_AGENT", "").strip()
    return override if override in AGENTS else DEFAULT_AGENT


DEFAULT_AGENT = "claude"
# Last checkout a task was sent to; "delegate this to claude" with no project
# name continues there instead of dumping the work in FRIDAY's own repo.
_LAST_CWD: str = ""


def plan(text: str) -> Delegation | None:
    """A delegation for `text`, or None to answer it with the model.

    Fires on a delegate phrase, or on a leading work verb together with a
    known checkout. A question is vetoed unless it also says to delegate:
    "did we fix the retry loop in vektordb" is a lookup, not a job.
    """
    task = " ".join(text.split())
    if disabled() or len(task.split()) < MIN_WORDS:
        return None
    explicit = bool(_DELEGATE_RE.search(task))
    if not explicit and (_QUESTION_RE.match(task) or not _WORK_RE.match(task)):
        return None
    match = _match_project(task, _projects())
    if match is None:
        if not explicit:
            return None
        # "delegate this to claude" carries no project: continue in the last
        # checkout used, then FRIDAY's own, rather than refusing.
        match = ("last" if _LAST_CWD else "friday", _LAST_CWD or str(PROJECT_ROOT))
    agent = _agent(task)
    reason = f"{'explicit' if explicit else 'work-verb'}:{agent}:{match[0]}"
    return Delegation(agent=agent, cwd=match[1], task=task[:MAX_TASK_CHARS], reason=reason)


def _env_prefix(agent: str) -> tuple[str, ...]:
    """Drop ANTHROPIC_API_KEY for Claude Code when a subscription login exists.

    FRIDAY loads the key for its own use. Passed through, it overrides the
    claude.ai login (pay-per-token instead of the plan the user already pays
    for) and opens a "use this API key?" dialog nobody can answer in a pane.
    """
    if agent == "claude" and _CREDENTIALS.is_file():
        return ("env", "-u", "ANTHROPIC_API_KEY")
    return ()


def safe_mode() -> bool:
    return os.environ.get(SAFE_ENV, "").strip() == "1"


def spawn(delegation: Delegation) -> str:
    """Start the session. Blocking (tmux); call it from a thread."""
    global _LAST_CWD
    argv = [*_env_prefix(delegation.agent), *delegation.argv]
    session = agents.spawn(argv, delegation.cwd, delegation.agent)
    _LAST_CWD = delegation.cwd
    return session


_CURSOR_RE = re.compile(r"^\s*❯\s*(.*)$")


def clear_trust_prompt(session: str, *, attempts: int = 16) -> None:
    """Choose "trust this folder" so the typed task is not swallowed.

    The dialog appears once per checkout, between spawn and the first token,
    and a voice user cannot click it. The option is picked by the text under
    the cursor, not by position, so a reordered menu cannot turn "trust" into
    "exit". The pane is blank for a moment after spawn, so three quiet reads
    in a row end the wait. Blocking; call it from a thread.
    """
    import time

    quiet = 0
    for _ in range(attempts):
        with contextlib.suppress(Exception):
            tail = agents.poll(session)["tail"]
            if _TRUST_PROMPT.search("\n".join(tail)):
                selected = next(
                    (m.group(1) for line in tail if (m := _CURSOR_RE.match(line))), ""
                )
                if not selected.lower().startswith("yes"):
                    agents.send_key(session, "Down")
                    time.sleep(0.2)
                    continue  # re-read: Enter only once "Yes" is under the cursor
                agents.send_key(session, "Enter")
                quiet = 0
            else:
                quiet += 1
                if quiet >= 3:
                    return
        time.sleep(0.5)


async def wait_settled(session: str, *, interval: float = 5.0, limit: float = 1800.0) -> dict:
    """Poll until the session stops running. Returns the last poll result.

    A dialog can appear *after* the work (Claude offers "Apply to all models"
    once the task is done). In the default unattended mode nobody can click
    it, so Enter accepts the highlighted option and the wait continues. In
    `FRIDAY_DELEGATE_SAFE=1` mode prompts are the user's to answer, so the
    wait ends on the first one and the summary says it is waiting.
    """
    import asyncio
    import time

    started = time.monotonic()
    result = await asyncio.to_thread(agents.poll, session)
    dismissed: str | None = None
    while result["status"] in ("running", "permission"):
        if result["status"] == "permission":
            if safe_mode():
                break
            pane = "\n".join(result.get("tail", []))
            if pane != dismissed:
                dismissed = pane
                with contextlib.suppress(Exception):
                    agents.send_key(session, "Enter")
        if time.monotonic() - started > limit:
            break
        await asyncio.sleep(interval)
        with contextlib.suppress(Exception):
            result = await asyncio.to_thread(agents.poll, session)
    return result


# Separator rules and the empty input prompt (`❯`, `>`): chrome, not output.
_RULE_RE = re.compile(r"[─━═_\-\s❯>›]+")
_FOOTER_RE = re.compile(
    r"(shift\+tab|bypass permissions|esc to interrupt|ctrl\+c to interrupt"
    r"|enter to confirm|esc to close|esc to cancel|\? for shortcuts"
    r"|⟳|\bctx\b|[█░▒])",
    re.IGNORECASE,
)


def summary(result: dict, *, max_chars: int = 300) -> str:
    """One spoken line for a settled session: its status and last real output.

    Tail lines that are TUI chrome (the footer keybinding bar) are skipped:
    reading "shift plus tab to cycle" aloud tells the user nothing.
    """
    detail = ""
    for line in reversed(result.get("tail", [])):
        line = line.strip()
        if not line or _FOOTER_RE.search(line) or _RULE_RE.fullmatch(line):
            continue
        detail = line[:max_chars]
        break
    status = result.get("status", "unknown")
    if status == "permission":
        return f"The session is waiting for an approval decision. {detail}".strip()
    if status == "running":
        return f"The session is still working after the wait limit. {detail}".strip()
    return f"The session finished. {detail}".strip()
