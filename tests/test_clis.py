"""The user's own CLIs as tools: config loading, argv handling, and send gating."""

from __future__ import annotations

import asyncio

import pytest

from friday import permissions, tools
from friday.permissions import PermissionDenied, Risk
from friday.tools import clis

FAKE = """#!/usr/bin/env python3
import sys, time
if sys.argv[1:2] == ["sleep"]:
    time.sleep(10)
print("argv=" + repr(sys.argv[1:]))
sys.exit(3 if sys.argv[1:2] == ["fail"] else 0)
"""


@pytest.fixture
def fake_cli(tmp_path, monkeypatch):
    program = tmp_path / "mycli"
    program.write_text(FAKE)
    program.chmod(0o755)
    return clis.Cli(
        name="mycli", program=str(program), about="test", risk=Risk.SAFE_REVERSIBLE,
        private=True, sends=(("mail", "send"),), deny=frozenset({"login"}), timeout=2,
    )


def test_load_resolves_programs_and_skips_bad_entries(tmp_path, monkeypatch):
    bindir = tmp_path / "bin"
    bindir.mkdir()
    (bindir / "real").write_text("#!/bin/sh\n")
    (bindir / "real").chmod(0o755)
    monkeypatch.setattr(clis, "_EXTRA_PATH", (bindir,))
    config = tmp_path / "clis.toml"
    config.write_text(
        '[real]\nabout = "x"\nrisk = "read_only"\nsends = ["mail send", "post"]\n'
        '[missing]\nabout = "not installed"\n'
        '[real-bad-risk]\ncommand = "real"\nrisk = "destructive"\n'
    )
    loaded = clis.load(config)
    assert [c.name for c in loaded] == ["real"]
    assert loaded[0].program == str(bindir / "real")
    assert loaded[0].sends == (("mail", "send"), ("post",))
    assert clis.load(tmp_path / "absent.toml") == []


def test_args_reach_the_program_verbatim_without_a_shell(fake_cli):
    out = asyncio.run(clis.run(fake_cli, ["play", "jo tum mere ho; rm -rf ~", "$HOME"]))
    assert out == "argv=['play', 'jo tum mere ho; rm -rf ~', '$HOME']"


def test_exit_code_is_reported(fake_cli):
    assert asyncio.run(clis.run(fake_cli, ["fail"])).endswith("[exit 3]")


def test_no_arguments_and_denied_commands_are_refused_but_help_is_not(fake_cli):
    with pytest.raises(PermissionDenied, match="interactive UI"):
        asyncio.run(clis.run(fake_cli, []))
    with pytest.raises(PermissionDenied, match="not available by voice"):
        asyncio.run(clis.run(fake_cli, ["login"]))
    assert "--help" in asyncio.run(clis.run(fake_cli, ["login", "--help"]))


def test_a_hanging_cli_is_killed_at_its_timeout(fake_cli):
    assert "timed out after 2s" in asyncio.run(clis.run(fake_cli, ["sleep"]))


def test_only_sending_commands_escalate_after_private_content(fake_cli, monkeypatch):
    monkeypatch.setitem(tools.TOOLS, fake_cli.tool_name, clis.tool_fn(fake_cli))
    monkeypatch.setitem(tools._CLI_BY_TOOL, fake_cli.tool_name, fake_cli)
    monkeypatch.setitem(permissions.RISK, fake_cli.tool_name, fake_cli.risk)
    seen: list[tuple[list[str], bool]] = []

    async def approve(request):
        seen.append((request.arguments["args"], request.escalated))
        return False  # what the systemd service answers for an escalated call

    async def call(args):
        return await tools.execute("t", fake_cli.tool_name, {"args": args},
                                   approve=approve, tainted=True)

    read = asyncio.run(call(["mail", "read", "7"]))
    assert not read.is_error and seen == []  # a safe_reversible read runs unprompted

    send = asyncio.run(call(["mail", "send", "--to", "x@example.com"]))
    assert send.is_error and "DENIED" in send.content
    assert seen == [(["mail", "send", "--to", "x@example.com"], True)]
