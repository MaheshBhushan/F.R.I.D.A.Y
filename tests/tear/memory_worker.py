"""JSON-lines worker that drives a real `friday.memory.Memory` for the tear
model test in memory.tear.ts. One request per stdin line, one reply per line.
Each `open` starts a fresh in-memory-path database."""

from __future__ import annotations

import json
import sys
import tempfile
from pathlib import Path

from friday.memory import Memory

mem: Memory | None = None
tmp: tempfile.TemporaryDirectory | None = None


def snapshot(m: Memory) -> dict:
    rows = m._conn.execute(
        "SELECT id, kind, project, text, importance, superseded_by FROM memories ORDER BY id"
    ).fetchall()
    return {
        "rows": [dict(r) for r in rows],
        "facts": [r["id"] for r in m.facts(limit=1000)],
    }


def handle(req: dict):
    global mem, tmp
    op = req["op"]
    if op == "open":
        if mem is not None:
            mem.close()
        tmp = tempfile.TemporaryDirectory()
        mem = Memory(Path(tmp.name) / "memory.db")
        return None
    assert mem is not None
    if op == "remember":
        return mem.record(req["text"], kind="semantic", project=req["project"],
                          importance=req["importance"], created_at=req["t"])
    if op == "turn":
        return mem.record(req["text"], kind="episodic", project=req["project"],
                          created_at=req["t"])
    if op == "forget":
        return mem.forget(req["id"], req.get("note"))
    if op == "consolidate":
        ids = [r["id"] for r in mem.settled_episodes(before=req["t"] + 1)]
        if not ids:
            return None
        return mem.consolidate(ids, req["summary"], created_at=req["t"])
    if op == "observe":
        return snapshot(mem)
    raise ValueError(op)


for line in sys.stdin:
    req = json.loads(line)
    try:
        out = {"ok": True, "result": handle(req)}
    except Exception as exc:  # report, do not die
        out = {"ok": False, "error": f"{type(exc).__name__}: {exc}"}
    sys.stdout.write(json.dumps(out) + "\n")
    sys.stdout.flush()
