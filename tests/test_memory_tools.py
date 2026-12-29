"""The memory tools: FRIDAY's own store and the bridge to the wiki and dejavu."""

from __future__ import annotations

import asyncio
import os

import pytest

from friday import memory, tools
from friday.tools import clis, memory_tools

ECHO = "#!/bin/sh\necho \"$(basename \"$0\") $*\"\n"


@pytest.fixture
def fake_bins(tmp_path, monkeypatch):
    bindir = tmp_path / "bin"
    bindir.mkdir()
    for name in ("wiki", "dejavu"):
        (bindir / name).write_text(ECHO)
        (bindir / name).chmod(0o755)
    monkeypatch.setattr(clis, "_EXTRA_PATH", (bindir,))
    return bindir


@pytest.fixture
def store(tmp_path, monkeypatch):
    mem = memory.Memory(tmp_path / "memory.db")
    monkeypatch.setattr(memory, "_STORE", mem)
    yield mem
    mem.close()


def test_history_searches_both_stores_with_bounded_session_terms(fake_bins):
    out = asyncio.run(memory_tools.recall_history(
        "what did we decide about the dealz discord bot last week"
    ))
    wiki, sessions = out.split("\n\n")
    assert wiki.startswith("## wiki\nwiki search -n 5 what did we decide")
    # Only a few content words reach dejavu, which requires them to co-occur.
    assert sessions.startswith("## sessions\ndejavu pack ")
    terms = sessions.split("dejavu pack ")[1].split(" --limit")[0].split()
    assert set(terms) == {"discord", "dealz", "bot"}


def test_history_reads_a_wiki_page_and_rejects_non_slugs(fake_bins):
    assert asyncio.run(memory_tools.recall_history(page="[[dealz-bot]]")) == "wiki read dealz-bot"
    assert "not a wiki slug" in asyncio.run(memory_tools.recall_history(page="../etc; rm"))


def test_history_reports_a_missing_tool_instead_of_failing(tmp_path, monkeypatch):
    monkeypatch.setattr(clis, "_EXTRA_PATH", ())
    monkeypatch.setenv("PATH", str(tmp_path))
    out = asyncio.run(memory_tools.recall_history("dealz", source="wiki"))
    assert out == "## wiki\n[wiki is not installed]"


def test_a_cancelled_search_kills_its_child(fake_bins, tmp_path):
    pidfile = tmp_path / "pid"
    (fake_bins / "wiki").write_text(f"#!/bin/sh\necho $$ > {pidfile}\nexec sleep 30\n")

    async def scenario():
        task = asyncio.create_task(memory_tools._run(["wiki"], 100))
        while not (pidfile.exists() and pidfile.read_text().strip()):
            await asyncio.sleep(0.01)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task

    asyncio.run(scenario())
    with pytest.raises(ProcessLookupError):
        os.kill(int(pidfile.read_text()), 0)


def test_history_output_taints_the_turn():
    # Transcripts and pages can hold text pasted from mail or the web.
    assert "recall_history" in tools.TAINT_SOURCES


def test_remember_recall_forget_round_trip(store):
    stored = asyncio.run(memory_tools.remember("Prefers German replies", "semantic", "eve"))
    row_id = int(stored.split("#")[1])
    assert f"#{row_id} [eve] Prefers German replies" in asyncio.run(memory_tools.recall("German"))
    assert "replaced by" in asyncio.run(memory_tools.forget(row_id, "Prefers English replies"))
    found = asyncio.run(memory_tools.recall("replies"))
    assert "English" in found and "German" not in found
