"""Memory as tools: what FRIDAY decides to keep, look up and retire.

`remember` writes a *fact* (`semantic`: who the user is, what they decided,
what a project is), not another turn log -- episodic rows are written by the
loop for every turn already. Facts are recalled on every turn (see
`memory.Memory.retrieve`), so they must be short, self-contained and true
after the turn that produced them ends.

`recall` and `forget` exist because retrieval is a fixed-size slice: when the
slice is not enough the model searches; when it is wrong the model retires the
row instead of stacking a contradicting one next to it.
"""

from __future__ import annotations

import time

from friday import memory as _memory

MAX_FACT_CHARS = 400
MAX_RECALL_ROWS = 20
DAY = 86400.0

REMEMBER_SPEC = {
    "name": "remember",
    "description": (
        "Store one fact for good, across sessions. Use it when the user states "
        "something durable -- who they are, a preference, a decision, a standing "
        "constraint, where a project stands -- including when they say 'remember "
        "that'. One fact per call, written so it reads correctly on its own "
        "months later (name the project, resolve 'it' and 'that'). Returns the "
        "row id. Facts are recalled every turn, so keep them short. Do not use "
        "it for one-off turn detail that retrieval would already find."
    ),
    "input_schema": {
        "type": "object",
        "properties": {
            "text": {
                "type": "string",
                "minLength": 5,
                "maxLength": MAX_FACT_CHARS,
                "description": "The fact, self-contained.",
            },
            "kind": {
                "type": "string",
                "enum": ["semantic", "procedural"],
                "description": (
                    "semantic: a fact about the user, a project or a decision. "
                    "procedural: how something is done here (a command, a route, "
                    "a convention)."
                ),
            },
            "project": {
                "type": "string",
                "description": "Project slug it belongs to; omit for general facts.",
            },
            "importance": {
                "type": "number",
                "minimum": 0.0,
                "maximum": 1.0,
                "description": "0.9+ for identity and standing instructions, ~0.5 default.",
            },
        },
        "required": ["text", "kind"],
        "additionalProperties": False,
    },
}

RECALL_SPEC = {
    "name": "recall",
    "description": (
        "Search long-term memory beyond what was already recalled into the "
        "prompt. Use it for 'what did we do/say about X', before asking the user "
        "to repeat themselves. Rows come back oldest id first with their ids, so "
        "a wrong one can be retired with `forget`."
    ),
    "input_schema": {
        "type": "object",
        "properties": {
            "query": {"type": "string", "description": "Words to match; omit for a project timeline."},
            "project": {"type": "string", "description": "Restrict to one project slug."},
            "days": {
                "type": "number",
                "minimum": 0,
                "description": "Only rows from the last N days.",
            },
            "limit": {"type": "integer", "minimum": 1, "maximum": MAX_RECALL_ROWS},
        },
        "additionalProperties": False,
    },
}

FORGET_SPEC = {
    "name": "forget",
    "description": (
        "Retire one remembered row by id (get ids from `recall`). Pass `note` "
        "with the corrected version when the memory is out of date, so the "
        "correction replaces it; omit `note` when it is simply no longer true."
    ),
    "input_schema": {
        "type": "object",
        "properties": {
            "id": {"type": "integer", "minimum": 1},
            "note": {
                "type": "string",
                "maxLength": MAX_FACT_CHARS,
                "description": "Corrected fact that supersedes the row.",
            },
        },
        "required": ["id"],
        "additionalProperties": False,
    },
}


def _project(value: object) -> str:
    if value is None:
        return ""
    return str(value).strip()[:64]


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
        importance=max(0.0, min(1.0, float(importance or 0.0))),
    )
    return f"remembered #{row_id}"


async def recall(
    query: object = None,
    project: object = None,
    days: object = None,
    limit: object = None,
) -> str:
    """READ_ONLY. Search memory, newest relevance first, with row ids."""
    count = max(1, min(MAX_RECALL_ROWS, int(limit or 10)))
    since = time.time() - float(days) * DAY if days else None
    rows = _memory.store().search(
        str(query or "").strip(), project=_project(project) or None, since=since, limit=count
    )
    if not rows:
        return "[nothing in memory matches]"
    return "\n".join(
        f"#{row['id']} [{row['project'] or 'general'}] {row['text']}" for row in rows
    )


async def forget(id: int, note: object = None) -> str:  # noqa: A002 - tool arg name
    """SAFE_REVERSIBLE. Supersede one row, or drop it."""
    replacement = " ".join(str(note).split())[:MAX_FACT_CHARS] if note else None
    result = _memory.store().forget(int(id), replacement)
    if result is None:
        return f"[#{int(id)} is not a live memory]"
    return f"forgot #{int(id)}" + (f", replaced by #{result}" if replacement else "")
