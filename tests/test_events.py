"""The event log is the only window into a live voice turn, so its own
failure modes matter: a log that swallows lines, or that lets a reply forge
extra entries, is worse than no log."""

import sys

import pytest

from friday.core import events


def test_info_events_are_written(monkeypatch, capsys):
    monkeypatch.setenv("FRIDAY_LOG", "info")
    events.emit("wake", model="alexa", score=0.812)
    line = capsys.readouterr().err.strip()
    assert "wake" in line and "model=alexa" in line and "score=0.812" in line


@pytest.mark.parametrize("level, call, shown", [
    ("info", lambda: events.debug("wake-score", score=0.3), False),
    ("debug", lambda: events.debug("wake-score", score=0.3), True),
    ("silent", lambda: events.emit("wake", model="alexa"), False),
])
def test_log_level_filters_events(monkeypatch, capsys, level, call, shown):
    monkeypatch.setenv("FRIDAY_LOG", level)
    call()
    assert bool(capsys.readouterr().err) is shown


def test_none_fields_are_dropped_not_printed(monkeypatch, capsys):
    monkeypatch.setenv("FRIDAY_LOG", "info")
    events.emit("route", tier="reflex", why=None)
    assert "why" not in capsys.readouterr().err


def test_a_multiline_reply_cannot_forge_log_entries(monkeypatch, capsys):
    # A reply is model output. If it were printed raw, "\n22:00:00 wake ..."
    # inside it would read as a genuine event to anyone tailing the log.
    monkeypatch.setenv("FRIDAY_LOG", "info")
    events.emit("reply", events.quote("line one\nline two"))
    err = capsys.readouterr().err
    assert err.count("\n") == 1
    assert "line one line two" in err


def test_quote_truncates_long_text():
    out = events.quote("x" * 500)
    assert len(out) < 200 and out.endswith('…"')


def test_quote_renders_empty_as_empty_quotes():
    # An empty transcript is the signature of "she woke but heard nothing",
    # so it has to be visible rather than a blank gap in the line.
    assert events.quote("") == '""'
    assert events.quote(None) == '""'


def test_a_broken_stream_does_not_raise(monkeypatch):
    class Exploding:
        def write(self, *_):
            raise OSError("log device went away")
        def flush(self):
            pass

    monkeypatch.setenv("FRIDAY_LOG", "info")
    monkeypatch.setattr(sys, "stderr", Exploding())
    events.emit("wake", model="alexa")  # must not propagate


# --------------------------------------------------- bounded shutdown

def test_shutdown_drain_is_under_the_units_stop_timeout():
    """A drain longer than TimeoutStopSec means systemd resolves the hang with
    SIGKILL. The budget only buys anything if it expires first."""
    import re
    from pathlib import Path

    from friday.core.app import SHUTDOWN_DRAIN_S

    unit = (Path(__file__).resolve().parent.parent
            / "deploy" / "friday.service").read_text()
    match = re.search(r"^TimeoutStopSec=(\d+)", unit, re.M)
    assert match, "unit has no TimeoutStopSec; the drain budget is unanchored"
    assert SHUTDOWN_DRAIN_S < int(match.group(1))
