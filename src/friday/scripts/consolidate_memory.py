"""Fold month-old episodic turns into one summary per project per month.

Retrieval keeps five episodic rows per turn, so an unbounded store slowly
buries the useful ones. This replaces a settled month of a project's turns with
one `summary` row and supersedes the raw rows. They stay in the database and
`recall` still searches them (`Memory.search(history=True)`); only the
per-turn prompt slice stops seeing them. A summary is not a fact, so it never
takes a slot from something the user asked FRIDAY to remember.

Template summary on purpose: no model call, no key, no cost, deterministic.

Runs daily from `deploy/friday-consolidate.timer`, or by hand:

    .venv/bin/python -m friday.scripts.consolidate_memory --dry-run
"""

from __future__ import annotations

import argparse
import time
from collections import defaultdict

from friday.memory import DEFAULT_DB_PATH, Memory

# A month is settled: nobody is still adding to it, and the raw turns stay
# searchable for a month before they leave the prompt slice.
MIN_AGE_DAYS = 30.0
MIN_ROWS = 3
MAX_LINES = 8
MAX_LINE_CHARS = 90
MAX_SUMMARY_CHARS = 700


def _summarise(month: str, lines: list[str]) -> str:
    shown = [line[:MAX_LINE_CHARS] for line in lines[:MAX_LINES]]
    if len(lines) > MAX_LINES:
        shown.append(f"...and {len(lines) - MAX_LINES} more")
    return f"{month}, {len(lines)} turns: {'; '.join(shown)}"[:MAX_SUMMARY_CHARS]


def consolidate(
    mem: Memory, *, min_age_days: float, min_rows: int, dry_run: bool
) -> list[tuple[str, str, int]]:
    """Fold settled turns. Returns (project, summary, folded count) per group."""
    groups: dict[tuple[str, str], list] = defaultdict(list)
    for row in mem.settled_episodes(time.time() - min_age_days * 86400.0):
        month = time.strftime("%Y-%m", time.localtime(row["created_at"]))
        groups[(row["project"], month)].append(row)

    done = []
    for (project, month), group in sorted(groups.items()):
        if len(group) < min_rows:
            continue
        summary = _summarise(month, [" ".join(str(r["text"]).split()) for r in group])
        if not dry_run:
            mem.consolidate(
                [int(r["id"]) for r in group],
                summary,
                project=project,
                created_at=group[-1]["created_at"],
            )
        done.append((project, summary, len(group)))
    return done


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="consolidate_memory")
    parser.add_argument("--db", default=str(DEFAULT_DB_PATH))
    parser.add_argument("--min-age-days", type=float, default=MIN_AGE_DAYS)
    parser.add_argument("--min-rows", type=int, default=MIN_ROWS)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args(argv)

    mem = Memory(args.db)
    try:
        for project, summary, folded in consolidate(
            mem, min_age_days=args.min_age_days, min_rows=args.min_rows,
            dry_run=args.dry_run,
        ):
            print(f"[{project or 'general'}] folded {folded}: {summary}")
    finally:
        mem.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
