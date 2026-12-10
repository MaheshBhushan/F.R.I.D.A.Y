"""Fold settled episodic rows into one durable summary per project.

Retrieval keeps five episodic rows per turn; without consolidation the store
grows and the useful rows age out of any text match. This replaces a night's
worth of related detail with one `semantic` row and supersedes the raw rows,
so history is kept but stops competing for the prompt.

Template summary on purpose: no model call, no key, deterministic, and the
lossage is bounded because the raw rows survive as superseded history.

Runs daily from `deploy/friday-consolidate.timer`, or by hand:

    .venv/bin/python -m friday.scripts.consolidate_memory --dry-run
"""

from __future__ import annotations

import argparse
import time
from collections import defaultdict

from friday.memory import DEFAULT_DB_PATH, Memory

# Rows younger than this are still being added to by the session that wrote
# them; rows older than the lookback have their own summaries already.
MIN_AGE = 6 * 3600.0
LOOKBACK = 7 * 86400.0
MIN_ROWS = 3
MAX_LINES = 8
MAX_LINE_CHARS = 90
MAX_SUMMARY_CHARS = 700
IMPORTANCE_PER_ROW = 0.1
MAX_IMPORTANCE = 0.6


def _summarise(lines: list[str], newest: float, oldest: float) -> str:
    shown = [line[:MAX_LINE_CHARS] for line in lines[:MAX_LINES]]
    if len(lines) > MAX_LINES:
        shown.append(f"...and {len(lines) - MAX_LINES} more")
    span = time.strftime("%Y-%m-%d %H:%M", time.localtime(oldest))
    end = time.strftime("%Y-%m-%d %H:%M", time.localtime(newest))
    body = "; ".join(shown)
    return f"Work in this window ({span} to {end}): {body}"[:MAX_SUMMARY_CHARS]


def consolidate(
    mem: Memory, *, days: float, min_rows: int, dry_run: bool
) -> list[tuple[str, str, int]]:
    """Consolidate settled rows. Returns (project, summary, folded count)."""
    now = time.time()
    since = now - days * 86400.0
    rows = mem._conn.execute(
        "SELECT id, project, text, created_at FROM memories "
        "WHERE kind = 'episodic' AND superseded_by IS NULL "
        "AND created_at <= ? AND created_at >= ? ORDER BY created_at",
        (now - MIN_AGE, since),
    ).fetchall()

    groups: dict[str, list[object]] = defaultdict(list)
    for row in rows:
        groups[row["project"]].append(row)

    done = []
    for project, group in sorted(groups.items()):
        if len(group) < min_rows:
            continue
        lines = [" ".join(str(r["text"]).split()) for r in group]
        summary = _summarise(lines, group[-1]["created_at"], group[0]["created_at"])
        if not dry_run:
            mem.consolidate(
                [int(r["id"]) for r in group],
                summary,
                project=project,
                importance=min(MAX_IMPORTANCE, IMPORTANCE_PER_ROW * len(group)),
            )
        done.append((project, summary, len(group)))
    return done


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="consolidate_memory")
    parser.add_argument("--db", default=str(DEFAULT_DB_PATH))
    parser.add_argument("--days", type=float, default=LOOKBACK / 86400.0)
    parser.add_argument("--min-rows", type=int, default=MIN_ROWS)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args(argv)

    mem = Memory(args.db)
    try:
        for project, summary, folded in consolidate(
            mem, days=args.days, min_rows=args.min_rows, dry_run=args.dry_run
        ):
            print(f"[{project or 'general'}] folded {folded}: {summary}")
    finally:
        mem.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
