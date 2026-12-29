"""Memory as tools: what FRIDAY keeps, looks up and retires, plus the user's
shared memory outside FRIDAY.

`remember` writes a *fact* (`semantic`: who the user is, what they decided,
what a project is), not another turn log -- the loop already records every
turn. Facts are recalled on every turn (`memory.Memory.retrieve`), so they
must be short, self-contained and still true after the turn ends.

`recall` searches FRIDAY's own store, folded history included; `forget`
retires a wrong row instead of stacking a contradiction next to it.

`recall_history` reaches the two stores every other agent on this machine
already writes: the wiki (`wiki`, curated topic pages) and past agent sessions
(`dejavu`, Claude Code / Codex / OMP transcripts). Both are local, sub-second
and free; neither is put into the prompt by default, because a slice of each on
every turn would cost tokens on the many turns that do not need them.
"""

from __future__ import annotations

import asyncio
import contextlib
import os
import re
import time

from friday import memory as _memory
from friday.tools import clis as _clis

MAX_FACT_CHARS = 400
MAX_RECALL_ROWS = 20
DAY = 86400.0
HISTORY_TIMEOUT = 8.0
HISTORY_CHARS = 3500
PAGE_CHARS = 4000
SESSION_TERMS = 3
_SLUG_RE = re.compile(r"^[a-z0-9][a-z0-9-]{0,80}$")
_WORD_RE = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.-]*")
# Function words, and the verbs of asking about the past, that would make
# `dejavu pack` demand they appear in the transcript.
_STOP = frozenset("""
the and for with from this that what when where which who how did does was were
are have has had about into onto your you our we they them there their then
than just also some any all can could would should will shall may might must
do done make made get got tell said say last week day month year ago before
after again still yet ever never please friday remember recall decide decided
decision talk talked discuss discussed happen happened work worked think thought
""".split())

REMEMBER_SPEC = {
    "name": "remember",
    "description": (
        "Store one durable fact across sessions: who the user is, a preference, "
        "a decision, a standing constraint, where a project stands, or anything "
        "after 'remember that'. One fact per call, readable on its own months "
        "later (name the project, resolve 'it'). Facts are recalled every turn, "
        "so keep them short."
    ),
    "input_schema": {
        "type": "object",
        "properties": {
            "text": {"type": "string", "minLength": 5, "maxLength": MAX_FACT_CHARS},
            "kind": {
                "type": "string",
                "enum": ["semantic", "procedural"],
                "description": "semantic: a fact or decision. procedural: how something is done.",
            },
            "project": {"type": "string", "description": "Project slug; omit if general."},
            "importance": {
                "type": "number", "minimum": 0.0, "maximum": 1.0,
                "description": "0.9+ identity and standing instructions; 0.5 default.",
            },
        },
        "required": ["text", "kind"],
        "additionalProperties": False,
    },
}

RECALL_SPEC = {
    "name": "recall",
    "description": (
        "Search FRIDAY's own memory beyond what was recalled into the prompt, "
        "including older folded turns. Rows carry ids for `forget`."
    ),
    "input_schema": {
        "type": "object",
        "properties": {
            "query": {"type": "string", "description": "Words to match; omit for a timeline."},
            "project": {"type": "string"},
            "days": {"type": "number", "minimum": 0, "description": "Only the last N days."},
            "limit": {"type": "integer", "minimum": 1, "maximum": MAX_RECALL_ROWS},
        },
        "additionalProperties": False,
    },
}

FORGET_SPEC = {
    "name": "forget",
    "description": (
        "Retire one memory row by id (from `recall`). Pass `note` with the "
        "corrected fact when it is out of date."
    ),
    "input_schema": {
        "type": "object",
        "properties": {
            "id": {"type": "integer", "minimum": 1},
            "note": {"type": "string", "maxLength": MAX_FACT_CHARS},
        },
        "required": ["id"],
        "additionalProperties": False,
    },
}

HISTORY_SPEC = {
    "name": "recall_history",
    "description": (
        "Search the user's long-term memory shared with their coding agents: "
        "the wiki of curated topic pages (projects, decisions, preferences, "
        "where things live) and past agent sessions. Use it for 'what did we "
        "decide/build/try', earlier work on a project, or a person or company "
        "with history, before saying you do not know. Pass `page` with a wiki "
        "slug from a result to read the whole page."
    ),
    "input_schema": {
        "type": "object",
        "properties": {
            "query": {"type": "string", "description": "The question or its key words."},
            "source": {"type": "string", "enum": ["all", "wiki", "sessions"]},
            "page": {"type": "string", "description": "Wiki slug to read in full."},
        },
        "additionalProperties": False,
    },
}


def _project(value: object) -> str:
    return "" if value is None else str(value).strip()[:64]


async def remember(
    text: str,
    kind: str,
    project: object = None,
    importance: object = 0.5,
) -> str:
    """SAFE_REVERSIBLE. Write one fact."""
    body = " ".join(str(text).split())
    if len(body) < 5:
        return "[not stored: fact too short]"
    row_id = _memory.store().record(
        body[:MAX_FACT_CHARS],
        kind=kind,
        project=_project(project),
        importance=max(0.0, min(1.0, float(0.5 if importance is None else importance))),
    )
    return f"remembered #{row_id}"


async def recall(
    query: object = None,
    project: object = None,
    days: object = None,
    limit: object = None,
) -> str:
    """READ_ONLY. Search FRIDAY's store, folded history included, with ids."""
    rows = _memory.store().search(
        str(query or "").strip(),
        project=_project(project) or None,
        since=time.time() - float(days) * DAY if days else None,
        limit=max(1, min(MAX_RECALL_ROWS, int(limit or 10))),
        history=True,
    )
    if not rows:
        return "[nothing in memory matches]"
    return "\n".join(f"#{r['id']} [{r['project'] or 'general'}] {r['text']}" for r in rows)


async def forget(id: int, note: object = None) -> str:  # noqa: A002 - tool arg name
    """SAFE_REVERSIBLE. Retire one row, optionally replacing it."""
    correction = " ".join(str(note).split())[:MAX_FACT_CHARS] if note else None
    result = _memory.store().forget(int(id), correction)
    if result is None:
        return f"[#{int(id)} is not a live memory]"
    return f"forgot #{int(id)}" + (f", replaced by #{result}" if correction else "")


# --- the user's shared memory: wiki + past agent sessions -------------------


async def _run(argv: list[str], limit: int) -> str:
    """Run a memory CLI without a shell; its output or a one-line failure."""
    program = _clis.which(argv[0])
    if program is None:
        return f"[{argv[0]} is not installed]"
    env = {**os.environ, "NO_COLOR": "1", "TERM": "dumb"}
    proc = await asyncio.create_subprocess_exec(
        program, *argv[1:],
        stdin=asyncio.subprocess.DEVNULL,
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.DEVNULL,
        env=env,
    )
    try:
        out, _ = await asyncio.wait_for(proc.communicate(), timeout=HISTORY_TIMEOUT)
    except (TimeoutError, asyncio.CancelledError) as exc:
        with contextlib.suppress(ProcessLookupError):
            proc.kill()
        await proc.wait()
        if isinstance(exc, asyncio.CancelledError):
            raise
        return f"[{argv[0]} timed out]"
    text = out.decode(errors="replace").strip()
    return text[:limit] if text else "[no matches]"


def _session_terms(query: str) -> list[str]:
    """The few content words `dejavu pack` should require together."""
    words = [w for w in _WORD_RE.findall(query) if len(w) > 2 and w.lower() not in _STOP]
    return sorted(set(words), key=lambda w: (-len(w), w))[:SESSION_TERMS]


async def recall_history(
    query: object = None,
    source: object = "all",
    page: object = None,
) -> str:
    """READ_ONLY, private. Wiki search or page, and/or bounded session excerpts."""
    if page:
        slug = str(page).strip().strip("[]")
        if not _SLUG_RE.match(slug):
            return f"[not a wiki slug: {slug!r}]"
        return await _run(["wiki", "read", slug], PAGE_CHARS)

    text = " ".join(str(query or "").split())
    if not text:
        return "[give a query or a wiki page]"
    which = str(source or "all")
    jobs: dict[str, asyncio.Task] = {}
    if which in ("all", "wiki"):
        jobs["wiki"] = asyncio.create_task(
            _run(["wiki", "search", "-n", "5", *text.split()[:12]], HISTORY_CHARS // 2)
        )
    terms = _session_terms(text)
    if which in ("all", "sessions") and terms:
        jobs["sessions"] = asyncio.create_task(_run(
            ["dejavu", "pack", *terms, "--limit", "3", "--budget-chars",
             str(HISTORY_CHARS // 2), "--max-chars", "500", "-q"],
            HISTORY_CHARS // 2 + 400,
        ))
    if not jobs:
        return "[no searchable words in the query]"
    results = await asyncio.gather(*jobs.values())
    return "\n\n".join(
        f"## {name}\n{out}" for name, out in zip(jobs, results, strict=True)
    )
