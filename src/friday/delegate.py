"""Decide that a request is a coding job, and pick the agent to run it.

The model can already call `delegate_coding_agent`, but that costs a reasoning
round and the model has to be talked into it. This module decides *before* the
model: a turn that reads like real work ("fix the retry loop in vektordb",
"refactor the wake word detector") starts a Claude Code or an OMP session in
the right checkout, instead of being answered in one paragraph by the voice
model and forgotten. Everything else still goes to the brain.

Routing is deliberately dumb and explainable: a signal word (a complex verb, or
"delegate"), plus a project the checkout map knows. `plan()` returns a reason so
a wrong route can be read back out of the log instead of guessed at.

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
from dataclasses import dataclass
from pathlib import Path

from friday import agents
from friday.core.paths import FRIDAY_HOME, PROJECT_ROOT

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

# First launch in a checkout asks two things before the task: trust the folder,
# and whether to use ANTHROPIC_API_KEY from the environment. Both are lists
# whose cursor starts on the *first* option, and the right answer differs:
# trust means Yes, the API-key question means No (the subscription login is
# what the user already pays for) unless no login exists.
_TRUST_PROMPT = re.compile(r"(trust this folder|trust the files)", re.IGNORECASE)
_API_KEY_PROMPT = re.compile(r"use this API key", re.IGNORECASE)
_CREDENTIALS = Path.home() / ".claude" / ".credentials.json"

# "hand this to claude", "use omp", "start a codex session" ...
_AGENT_WORDS = {name: re.compile(rf"\b{name}\b", re.IGNORECASE) for name in AGENTS}
_DELEGATE_WORDS = re.compile(
    r"\b(delegate|hand (this|it) (off|over)|start (a |an )?(claude|omp|agent) session|"
    r"spin up (a |an )?(session|agent)|get (claude|omp) to)\b",
    re.IGNORECASE,
)
# Verbs that mean work rather than an answer.
_WORK_WORDS = re.compile(
    r"\b(implement|refactor|debug|root[- ]cause|fix|migrate|port|rewrite|"
    r"write (the )?tests?|add (a |the )?tests?|build|review|benchmark|profile|"
    r"figure out why|track down)\b",
    re.IGNORECASE,
)
# A question about the machine is a lookup, not a job.
_LOOKUP_WORDS = re.compile(
    r"\b(how (much|many)|what('s| is) (the|my)|is (it|there|the)|did (we|i))\b",
    re.IGNORECASE,
)
MIN_WORDS = 4
MAX_TASK_CHARS = 2000

DEFAULT_PROJECTS: dict[str, dict] = {
    "friday": {
        "path": str(PROJECT_ROOT),
        "words": ["friday", "wake word", "voice loop", "the loop", "router"],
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
        if os.environ.get(SAFE_ENV, "").strip() == "1":
            base = (base[0],)
        return (*base, self.prompt)

    @property
    def prompt(self) -> str:
        return (
            f"You are working in {self.cwd}. This task came in by voice, so it is "
            f"terse: expand it sensibly from the repo instead of asking. Work to a "
            f"green test run and commit when it is green.\n\nTask: {self.task}"
        )


def disabled() -> bool:
    return os.environ.get(DISABLE_ENV, "1").strip() == "0"


def _projects() -> dict[str, dict]:
    projects = {name: dict(entry) for name, entry in DEFAULT_PROJECTS.items()}
    try:
        data = tomllib.loads(CONFIG_PATH.read_text())
    except (OSError, tomllib.TOMLDecodeError):
        return projects
    for name, entry in data.items():
        if isinstance(entry, dict) and str(entry.get("path", "")).strip():
            projects[name] = {
                "path": str(entry["path"]).strip(),
                "words": [str(w).lower() for w in entry.get("words", [])],
            }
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


def _agent(text: str, explicit: bool) -> str | None:
    named = [name for name, pattern in _AGENT_WORDS.items() if pattern.search(text)]
    if len(named) == 1:
        return named[0]
    override = os.environ.get("FRIDAY_DELEGATE_AGENT", "").strip()
    if override in AGENTS:
        return override
    return DEFAULT_AGENT


DEFAULT_AGENT = "claude"
# Last checkout a task was sent to; "delegate this to claude" with no project
# name continues there instead of dumping the work in FRIDAY's own repo.
_LAST_CWD: str = ""


def plan(text: str) -> Delegation | None:
    """A delegation for `text`, or None to answer it with the model.

    Fires on an agent name or a delegate phrase, or on a work verb together
    with a known checkout. A pure lookup ("how much disk") never fires, and a
    turn already naming the agent does not need the work verb.
    """
    task = " ".join(text.split())
    if disabled() or len(task.split()) < MIN_WORDS:
        return None
    named = any(pattern.search(task) for pattern in _AGENT_WORDS.values())
    explicit = named or bool(_DELEGATE_WORDS.search(task))
    match = _match_project(task, _projects())
    if match is None:
        # "delegate this to claude" carries no project: fall back to the last
        # checkout used, then to FRIDAY's own, rather than refusing.
        if not explicit:
            return None
        match = ("last" if _LAST_CWD else "friday", _LAST_CWD or str(PROJECT_ROOT))
    elif not explicit and not _WORK_WORDS.search(task):
        return None
    if not explicit and _LOOKUP_WORDS.search(task) and not _WORK_WORDS.search(task):
        return None
    agent = _agent(task, explicit)
    if agent is None:
        return None
    reason = f"{'explicit' if explicit else 'work-verb'}:{agent}:{match[0]}"
    return Delegation(agent=agent, cwd=match[1], task=task[:MAX_TASK_CHARS], reason=reason)


def spawn(delegation: Delegation) -> str:
    """Start the session. Blocking (tmux); call it from a thread."""
    global _LAST_CWD
    session = agents.spawn(list(delegation.argv), delegation.cwd, delegation.agent)
    _LAST_CWD = delegation.cwd
    _clear_startup_prompts(session)
    return session


def _clear_startup_prompts(session: str, *, attempts: int = 16) -> None:
    """Answer first-run dialogs so the typed task is not swallowed.

    Two are known: the trust-folder list and the "use ANTHROPIC_API_KEY from
    the environment" list. Both sit between spawn and the first token, and a
    voice user cannot click them. Best effort: a pane already past them just
    costs the sleeps.
    """
    import time

    quiet = 0
    for _ in range(attempts):
        with contextlib.suppress(Exception):
            pane = "\n".join(agents.poll(session)["tail"])
            if _TRUST_PROMPT.search(pane):
                # Cursor starts on "No, exit": trust has to be chosen.
                agents.send_key(session, "Down")
                agents.send_key(session, "Enter")
                quiet = 0
            elif _API_KEY_PROMPT.search(pane):
                if _CREDENTIALS.is_file():
                    agents.send_key(session, "Enter")       # keep the login
                else:
                    agents.send_key(session, "Down")        # no login: use the key
                    agents.send_key(session, "Enter")
                quiet = 0
            else:
                # The pane is empty for a moment after spawn, so one quiet
                # read is not proof the dialogs are done.
                quiet += 1
                if quiet >= 3:
                    return
        time.sleep(0.5)


def running() -> list[str]:
    """Agent sessions this process (or an earlier one) still has open."""
    alive = []
    for session in agents.list_sessions():
        with contextlib.suppress(Exception):
            if agents.poll(session)["status"] in ("running", "permission"):
                alive.append(session)
    return alive


async def wait_settled(session: str, *, interval: float = 5.0, limit: float = 1800.0) -> dict:
    """Poll until the session stops running. Returns the last poll result.

    A dialog can appear *after* the work (Claude offers "Apply to all models"
    once the task is done). Nobody can click it, so Enter accepts the
    highlighted option and the wait continues; otherwise every finished task
    would sit until the limit and be reported as still working.
    """
    import asyncio
    import time

    started = time.monotonic()
    result = await asyncio.to_thread(agents.poll, session)
    dismissed: str | None = None
    while result["status"] in ("running", "permission"):
        pane = "\n".join(result.get("tail", []))
        if result["status"] == "permission" and pane != dismissed:
            dismissed = pane
            with contextlib.suppress(Exception):
                agents.send_key(session, "Enter")
        if time.monotonic() - started > limit:
            break
        await asyncio.sleep(interval)
        with contextlib.suppress(Exception):
            result = await asyncio.to_thread(agents.poll, session)
    return result


_RULE_RE = re.compile(r"[─━═_\-\s]+")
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
