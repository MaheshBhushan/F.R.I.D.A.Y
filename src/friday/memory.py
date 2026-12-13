"""Long-term memory: persisted turns/events, retrieved as a small relevance-
ranked slice, never dumped whole into a prompt.

One table, one `kind` column (working/episodic/semantic/procedural) rather
than four tables or four classes -- no query today needs the split. Rows
carry `project` and `created_at` so retrieval can filter by relevance,
project, recency, and importance, and so project-timeline questions
("what happened on X this week") are a plain WHERE clause.

Storage is stdlib `sqlite3` with an FTS5 virtual table (rung 3, no vector
DB, no embeddings, no ORM). FTS5 is compiled into every CPython build this
project targets, but availability is checked at connection time and raised
loudly rather than assumed -- see `_check_fts5`.

Consolidation replaces a set of raw related rows with one summary row: the
raw rows are marked `superseded_by = <summary id>` and excluded from
retrieval, rather than deleted, so history is not destroyed.

Satisfies `friday.brain.MemoryRetriever`: `async def retrieve(query) -> str`.
"""

from __future__ import annotations

import os
import re
import sqlite3
import time
from pathlib import Path

from friday.core.paths import FRIDAY_HOME

DEFAULT_DB_PATH = Path(os.environ.get("FRIDAY_MEMORY_DB", FRIDAY_HOME / "memory.db"))

# Retrieval payload cap. ~4 chars/token is the accepted estimate for this
# project; 800 tokens * 4 chars/token.
MAX_RETRIEVE_CHARS = 800 * 4

# `summary` is what consolidation writes: searchable by text like a turn, but
# neither a fact recalled every turn nor raw material for the next fold.
KINDS = ("working", "episodic", "semantic", "procedural", "summary")
# Set by `forget`, never by `record`: such a row is out of every search.
RETIRED = "retired"

# Kinds recalled on every turn regardless of wording: what the user asked to be
# remembered. Episodic rows and summaries only surface on a text match.
FACT_KINDS = ("semantic", "procedural")
MAX_FACTS = 6
MAX_EPISODIC = 5
# Share of the payload the stable facts may take before the episodic slice.
FACT_BUDGET_SHARE = 0.35
# The same turn text recorded twice within this window is one event. Facts
# dedupe for good: a repeated fact would only take another per-turn slot.
DEDUPE_SECONDS = 60.0

_STORE: Memory | None = None


def store() -> Memory:
    """Process-wide store on `DEFAULT_DB_PATH` (`$FRIDAY_MEMORY_DB`).

    The tools and the loop share one connection: a second `sqlite3.connect`
    on the same file would serialise against this one's writes.
    """
    global _STORE
    if _STORE is None:
        _STORE = Memory(DEFAULT_DB_PATH)
    return _STORE


_SCHEMA = """
CREATE TABLE IF NOT EXISTS memories (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    kind TEXT NOT NULL,
    project TEXT NOT NULL DEFAULT '',
    text TEXT NOT NULL,
    importance REAL NOT NULL DEFAULT 0.0,
    created_at REAL NOT NULL,
    superseded_by INTEGER
);

CREATE INDEX IF NOT EXISTS idx_memories_project_created
    ON memories(project, created_at);

-- `facts()` runs on every reasoning turn.
CREATE INDEX IF NOT EXISTS idx_memories_kind_importance
    ON memories(kind, importance, created_at);

CREATE VIRTUAL TABLE IF NOT EXISTS memories_fts USING fts5(
    text,
    content='memories',
    content_rowid='id',
    tokenize='unicode61'
);

CREATE TRIGGER IF NOT EXISTS memories_ai AFTER INSERT ON memories BEGIN
    INSERT INTO memories_fts(rowid, text) VALUES (new.id, new.text);
END;

CREATE TRIGGER IF NOT EXISTS memories_ad AFTER DELETE ON memories BEGIN
    INSERT INTO memories_fts(memories_fts, rowid, text) VALUES ('delete', old.id, old.text);
END;

CREATE TRIGGER IF NOT EXISTS memories_au AFTER UPDATE ON memories BEGIN
    INSERT INTO memories_fts(memories_fts, rowid, text) VALUES ('delete', old.id, old.text);
    INSERT INTO memories_fts(rowid, text) VALUES (new.id, new.text);
END;
"""


def _check_fts5(conn: sqlite3.Connection) -> None:
    """Fail loudly (not silently degrade) if FTS5 isn't compiled in."""
    try:
        conn.execute("CREATE VIRTUAL TABLE IF NOT EXISTS __fts5_probe USING fts5(x)")
        conn.execute("DROP TABLE __fts5_probe")
    except sqlite3.OperationalError as exc:
        raise RuntimeError(
            "sqlite3 build lacks FTS5 -- friday.memory requires it"
        ) from exc


# Characters FTS5's query-string parser treats specially. A stored memory may
# legitimately contain any of these; a *query* built from raw user speech
# must not let them reach MATCH unescaped, or it can throw (bad NEAR/column
# syntax) or silently change what matches.
_FTS_TOKEN_RE = re.compile(r"[A-Za-z0-9_]+")


def _fts_query(raw: str) -> str | None:
    """Turn free-text user input into a safe FTS5 MATCH query: every token
    double-quoted (which disables FTS5 operator syntax for it) and ANDed.
    Returns None if there are no indexable tokens."""
    tokens = _FTS_TOKEN_RE.findall(raw)
    if not tokens:
        return None
    return " AND ".join(f'"{t}"' for t in tokens)


class Memory:
    """FRIDAY's long-term memory store. Satisfies `brain.MemoryRetriever`."""

    def __init__(self, path: Path = DEFAULT_DB_PATH) -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._conn = sqlite3.connect(self.path)
        self._conn.row_factory = sqlite3.Row
        _check_fts5(self._conn)
        self._conn.executescript(_SCHEMA)
        self._conn.commit()

    def close(self) -> None:
        self._conn.close()

    # -- writes --------------------------------------------------------

    def record(
        self,
        text: str,
        *,
        kind: str = "episodic",
        project: str = "",
        importance: float = 0.0,
        created_at: float | None = None,
    ) -> int:
        """Persist one raw event/turn. Returns its row id."""
        if kind not in KINDS:
            raise ValueError(f"unknown kind {kind!r}, expected one of {KINDS}")
        ts = time.time() if created_at is None else created_at
        since = 0.0 if kind in FACT_KINDS else ts - DEDUPE_SECONDS
        existing = self._conn.execute(
            "SELECT id FROM memories WHERE kind = ? AND project = ? AND text = ? "
            "AND superseded_by IS NULL AND created_at >= ? ORDER BY id DESC LIMIT 1",
            (kind, project, text, since),
        ).fetchone()
        if existing is not None:
            return existing["id"]
        cur = self._conn.execute(
            "INSERT INTO memories (kind, project, text, importance, created_at) "
            "VALUES (?, ?, ?, ?, ?)",
            (kind, project, text, importance, ts),
        )
        self._conn.commit()
        return cur.lastrowid

    def consolidate(
        self,
        raw_ids: list[int],
        summary: str,
        *,
        project: str = "",
        importance: float = 0.0,
        created_at: float | None = None,
    ) -> int:
        """Replace `raw_ids` with one `summary` row. The raw rows are marked
        `superseded_by` (not deleted): out of the prompt slice, still reachable
        through `search(history=True)`."""
        summary_id = self.record(
            summary,
            kind="summary",
            project=project,
            importance=importance,
            created_at=created_at,
        )
        self._conn.executemany(
            "UPDATE memories SET superseded_by = ? WHERE id = ?",
            [(summary_id, rid) for rid in raw_ids],
        )
        self._conn.commit()
        return summary_id

    def forget(self, row_id: int, note: str | None = None) -> int | None:
        """Retire one row so no search returns it, history included. With
        `note`, a correction takes its place with the same project and
        importance. Rows a forgotten summary had folded return to the live
        store, so the turns behind a wrong summary are not lost with it.
        Returns the correction's id, the row's own id without a note, or None
        if the id is unknown or already forgotten."""
        row = self._conn.execute(
            "SELECT id, project, importance FROM memories WHERE id = ? AND kind != ?",
            (row_id, RETIRED),
        ).fetchone()
        if row is None:
            return None
        # Retire first: a note equal to this row's own text would otherwise
        # dedupe in `record` to the row being retired, and the fact is lost.
        self._conn.execute(
            "UPDATE memories SET superseded_by = ?, kind = ? WHERE id = ?",
            (row_id, RETIRED, row_id),
        )
        self._conn.execute(
            "UPDATE memories SET superseded_by = NULL WHERE superseded_by = ? AND kind != ?",
            (row_id, RETIRED),
        )
        replacement = row_id
        if note:
            replacement = self.record(
                note, kind="semantic", project=row["project"],
                importance=max(row["importance"], 0.5),
            )
            self._conn.execute(
                "UPDATE memories SET superseded_by = ? WHERE id = ?", (replacement, row_id),
            )
        self._conn.commit()
        return replacement

    # -- reads -----------------------------------------------------------

    def search(
        self,
        query: str,
        *,
        project: str | None = None,
        since: float | None = None,
        limit: int = 5,
        history: bool = False,
    ) -> list[sqlite3.Row]:
        """Relevance-ranked (BM25) rows, filtered by project/recency.

        Superseded rows are excluded unless `history` is set: the prompt slice
        wants the consolidated summary, but a deliberate recall must still
        reach the detail a summary folded away. Forgotten rows stay out either
        way. `limit` caps the row count returned -- callers needing every row
        in a window (timeline queries) pass a query of '' to skip the MATCH
        clause instead of raising `limit`."""
        clauses = [f"m.kind != '{RETIRED}'" if history else "m.superseded_by IS NULL"]
        params: list = []
        fts_q = _fts_query(query) if query else None

        if fts_q is not None:
            base = (
                "SELECT m.* FROM memories m "
                "JOIN memories_fts f ON f.rowid = m.id "
                "WHERE f.text MATCH ? AND "
            )
            params.append(fts_q)
            order = "bm25(memories_fts)"
        else:
            base = "SELECT m.* FROM memories m WHERE "
            order = "m.created_at DESC"

        if project:
            clauses.append("m.project = ?")
            params.append(project)
        if since is not None:
            clauses.append("m.created_at >= ?")
            params.append(since)

        sql = base + " AND ".join(clauses) + f" ORDER BY {order} LIMIT ?"
        params.append(limit)
        return self._conn.execute(sql, params).fetchall()

    def facts(self, *, limit: int = MAX_FACTS) -> list[sqlite3.Row]:
        """Stable rows: what the user told FRIDAY to remember, and what
        consolidation distilled. Highest importance first, then newest."""
        marks = ",".join("?" * len(FACT_KINDS))
        return self._conn.execute(
            f"SELECT * FROM memories WHERE superseded_by IS NULL AND kind IN ({marks}) "
            "ORDER BY importance DESC, created_at DESC LIMIT ?",
            (*FACT_KINDS, limit),
        ).fetchall()

    @staticmethod
    def _line(row: sqlite3.Row, label: str, allowance: int) -> str | None:
        """One retrieval line, clipped to `allowance`. None when nothing fits."""
        if allowance <= 1:
            return None
        line = f"[{label}{row['project'] or 'general'}] {row['text']}"
        return line if len(line) <= allowance else line[: allowance - 1]

    async def retrieve(self, query: str) -> str:
        """`MemoryRetriever` seam: stable facts first, then the relevance
        slice, capped so memory can never dump itself into the prompt. Runs on
        the stdlib sqlite3 connection, which is synchronous but fast enough
        (see tests) not to need a thread hop for this row count.

        Facts are recalled even when the query's wording does not match them --
        a remembered preference or decision is worth nothing if it only
        surfaces when the same words come back. Episodic rows fill the rest of
        the budget on a text match only.
        """
        budget = MAX_RETRIEVE_CHARS
        fact_allowance = int(MAX_RETRIEVE_CHARS * FACT_BUDGET_SHARE)
        lines: list[str] = []
        seen: set[int] = set()

        for row in self.facts():
            line = self._line(row, "fact: ", fact_allowance)
            if line is None:
                break
            lines.append(line)
            seen.add(row["id"])
            fact_allowance -= len(line) + 1
            budget -= len(line) + 1

        for row in self.search(query, limit=MAX_EPISODIC):
            if row["id"] in seen:
                continue
            line = self._line(row, "", budget)
            if line is None:
                break
            lines.append(line)
            budget -= len(line) + 1
        return "\n".join(lines)

    def timeline(self, project: str, *, since: float, limit: int = 200) -> list[sqlite3.Row]:
        """Every non-superseded row for `project` at or after `since`,
        newest first -- the project-timeline query ("what happened this
        week"), independent of text relevance."""
        return self.search("", project=project, since=since, limit=limit)

    def settled_episodes(self, before: float) -> list[sqlite3.Row]:
        """Live episodic rows created before `before`, oldest first -- the
        input to consolidation."""
        return self._conn.execute(
            "SELECT id, project, text, created_at FROM memories "
            "WHERE kind = 'episodic' AND superseded_by IS NULL AND created_at < ? "
            "ORDER BY created_at",
            (before,),
        ).fetchall()
