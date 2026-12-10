"""Write `clis.generated.toml`: every user-level executable FRIDAY may drive.

Hand-writing a registry entry per tool was the bottleneck: 10 curated CLIs
against ~90 installed. This walks the user bin directories, asks each program
for `--help`, keeps the first useful lines it prints, and writes the registry
that `friday.tools.clis.load` reads *after* the hand-written file -- so
curation is never overwritten, and a tool the scan misses can still be added
by hand.

    .venv/bin/python -m friday.scripts.scan_clis --dry-run
    .venv/bin/python -m friday.scripts.scan_clis           # writes the file

Every generated entry is `machine_modifying`. Promoting one to `read_only`, or
giving it a deny list, is a curation decision: copy it into `clis.toml`.
"""

from __future__ import annotations

import argparse
import contextlib
import functools
import os
import re
import shutil
import signal
import subprocess
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from friday.tools.clis import _NAME_RE, CONFIG_PATH, _generated_path, _parse

TARGET = _generated_path(CONFIG_PATH)
HELP_TIMEOUT = 3.0
MAX_ABOUT = 320
MIN_ABOUT = 12
MAX_ABOUT_LINES = 4
MAX_LINE = 110

# Shell plumbing, coreutils and things FRIDAY already has a dedicated tool for.
# Agent CLIs stay in: "start a Codex run on the parser" is exactly the kind of
# request that must not need the tool's name spoken.
SKIP = frozenset("""
sh bash zsh fish dash env xargs tee yes seq test true false echo printf sleep
ls cat cp mv rm ln mkdir rmdir touch chmod chown stat file du df mount umount
which whereis type command builtin unalias readlink realpath basename dirname
head tail wc sort uniq tr cut paste diff patch cmp od strings nl fold column
grep rg fd find sed awk gawk jq yq perl python python3 pip pip3 uv node bun npm
npx pnpm yarn deno tsc oxlint kill pkill pgrep ps top htop btop free uname id who
whoami uptime date cal bc dc man less more most watch timeout nohup disown
ssh scp rsync sftp tar gzip gunzip zstd unzip zip 7z curl wget docker
podman sudo doas systemctl journalctl dmesg lsblk blkid lsof ss netstat ip ping
nmcli pactl wpctl playerctl notify-send xdg-open open gio ffmpeg convert magick
friday
""".split())

# Language toolchains and their proxies: a dozen rustup shims or a python3.N are
# not "the user's tools", and each one is a wasted registry entry.
SKIP_TOOLCHAIN = frozenset("""
cargo cargo-clippy cargo-fmt cargo-miri clippy-driver rls rust-analyzer rust-gdb
rust-gdbgui rust-lldb rustc rustdoc rustfmt rustup python3.11 python3.12
python3.13 python3.14 tmux git node npm npx
""".split())

# GUI launchers, only reached by a `--dir /usr/bin` scan: `steam --help` boots
# the whole pressure-vessel runtime and puts a zenity error dialog on screen
# when the container cannot open X. Their `.desktop` entries already reach them
# through `open_app`.
SKIP_GUI = frozenset({"steam", "steam_msg.sh"})

# Backup copies, shell fragments and lock files in a bin dir.
_SKIP_SUFFIX = (".sh", ".lock")


def _skip_name(name: str) -> bool:
    return (
        name in SKIP
        or name in SKIP_TOOLCHAIN
        or name in SKIP_GUI
        # MCP servers (`fleet-mcp`, `playwright-mcp-desktop`) start a server
        # when run: they are for agent harnesses, not one-shot voice calls.
        or "mcp" in name.split("-")
        or name.startswith("__")
        or name.startswith(".")
        or name.endswith(_SKIP_SUFFIX)
        or ".bak-" in name
    )


# Tools whose output carries mail, messages or session transcripts.
PRIVATE = frozenset({
    "inboxkit", "inboxkit-app", "thd", "thd-mail-alerts", "li", "tg", "later",
    "dejavu", "deja", "wiki",
})
# Tools that send or publish as the user on some subcommand.
SENDS = {
    "thd": ["mail send", "mail reply", "mail forward", "ilearn submit"],
    "li": ["send", "post", "comment", "repost", "connect", "accept"],
    "inboxkit": ["send"],
    "tg": ["send"],
    "docshare": ["upload"],
    "later": ["add"],
}
# Nobody answers a prompt at 3 a.m.; these hold the command stream open.
DENY = {
    "herdr": ["tui", "automate", "mod"],
    "omp": ["tui"],
    "claude": ["tui"],
    "codex": ["tui"],
    "fleet": ["cu"],
    "takeover": ["share"],
}

_USAGE_RE = re.compile(r"^\s*(usage|options|flags)\b", re.IGNORECASE)
# First lines of a program that died on `--help` instead of explaining itself.
_NOISE_RE = re.compile(
    r"^(traceback|file \"|fatal|error|warning|unknown option|here is|note|note:|"
    r"see:|\{|\}|\[|[0-9]+$)",
    re.IGNORECASE,
)


_ANSI_RE = re.compile(r"\x1b\[[0-9;?]*[A-Za-z]")
_CTRL_RE = re.compile(r"[\x00-\x08\x0b-\x1f\x7f]")


def _clean(text: str) -> str:
    """TOML-safe prose: help output carries colour escapes and control bytes."""
    return _CTRL_RE.sub("", _ANSI_RE.sub("", text))


def _describe(program: Path, *, cwd: str) -> str:
    """The useful first lines of `--help` (stdout, else stderr), or "".

    More than one line on purpose: a bare description makes the model call
    `cli_help` to learn the subcommands, and that costs a tool round. Usage
    lines are dropped, subcommand lines are kept.

    `cwd` is a throwaway directory: plenty of programs ignore `--help` and run,
    writing keys, logs and build output wherever they were started.
    """
    env = {**os.environ, "NO_COLOR": "1", "TERM": "dumb", "COLUMNS": "80"}
    # Own session, killed as a group on timeout: some programs daemonise on
    # `--help` (healthd leaves a bash wrapper running with ppid 1) and would
    # otherwise sit there for the rest of the login session.
    try:
        proc = subprocess.Popen(
            [str(program), "--help"],
            stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, errors="replace",
            env=env, stdin=subprocess.DEVNULL, start_new_session=True, cwd=cwd,
        )
    except OSError:
        return ""
    try:
        out, err = proc.communicate(timeout=HELP_TIMEOUT)
    except subprocess.TimeoutExpired:
        with contextlib.suppress(OSError):
            os.killpg(proc.pid, signal.SIGKILL)
        out, err = proc.communicate()
    kept: list[str] = []
    for raw in (out or "").splitlines() + (err or "").splitlines():
        line = " ".join(_clean(raw).split())
        if (
            len(line) < MIN_ABOUT
            or _USAGE_RE.match(line)
            or _NOISE_RE.match(line)
            or len(line.split()) < 2
        ):
            continue
        kept.append(line[:MAX_LINE])
        if len(kept) == MAX_ABOUT_LINES:
            break
    return "; ".join(kept)[:MAX_ABOUT]


def _candidates(dirs: list[Path]) -> dict[str, Path]:
    found: dict[str, Path] = {}
    for directory in dirs:
        try:
            entries = sorted(directory.iterdir())
        except OSError:
            continue
        for path in entries:
            if path.name in found or _skip_name(path.name) or not _NAME_RE.match(path.name):
                continue
            resolved = shutil.which(path.name, path=str(directory))
            if resolved is None:
                continue
            found[path.name] = Path(resolved)
    return found


def scan(dirs: list[Path], *, curated: set[str]) -> dict[str, dict]:
    """Registry entries for the programs in `dirs`.

    `curated` holds the resolved paths of the hand-written CLIs: an alias of a
    curated program (`graveyard` for `gm`) is skipped, or it would run without
    the curated deny list. Aliases among the scanned ones (`o`/`omp`,
    `deja`/`dejavu`) collapse to one entry under the program's own name, which
    is also the name `DENY`, `SENDS` and `PRIVATE` are keyed by.
    """
    by_program: dict[str, list[tuple[str, Path]]] = {}
    for name, path in _candidates(dirs).items():
        real = os.path.realpath(path)
        if real not in curated:
            by_program.setdefault(real, []).append((name, path))
    candidates: dict[str, Path] = {}
    for real, names in by_program.items():
        own = os.path.basename(real)
        name, path = next(
            ((n, p) for n, p in names if n == own), max(names, key=lambda np_: len(np_[0]))
        )
        candidates[name] = path
    # Each probe can block for HELP_TIMEOUT, so run them together: serially the
    # ~90 programs cost over a minute, mostly waiting on the ones that start a
    # TUI instead of printing help.
    with tempfile.TemporaryDirectory(prefix="friday-scan-") as scratch, \
            ThreadPoolExecutor(max_workers=12) as pool:
        probe = functools.partial(_describe, cwd=scratch)
        described = dict(zip(candidates, pool.map(probe, candidates.values()), strict=True))

    return {
        name: {
            "about": about,
            "risk": "machine_modifying",
            "private": name in PRIVATE,
            "sends": SENDS.get(name, []),
            "deny": DENY.get(name, []),
        }
        # A program that prints no help cannot be described, and probing it
        # again from a voice turn would just run it.
        for name, about in described.items()
        if about
    }


def render(entries: dict[str, dict]) -> str:
    lines = [
        "# Written by `python -m friday.scripts.scan_clis`. Regenerate rather than",
        "# edit: hand-written entries in clis.toml always win over these.",
        "",
    ]
    for name in sorted(entries):
        entry = entries[name]
        lines.append(f"[{name}]")
        lines.append(f"about = {_quote(entry['about'])}")
        lines.append(f"risk = {_quote(entry['risk'])}")
        if entry["private"]:
            lines.append("private = true")
        if entry["sends"]:
            lines.append(f"sends = {_list(entry['sends'])}")
        if entry["deny"]:
            lines.append(f"deny = {_list(entry['deny'])}")
        lines.append("")
    return "\n".join(lines)


def _quote(text: str) -> str:
    return '"' + text.replace("\\", "\\\\").replace('"', '\\"') + '"'


def _list(values: list[str]) -> str:
    return "[" + ", ".join(_quote(value) for value in values) + "]"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="scan_clis")
    parser.add_argument("--dir", action="append", default=None,
                        help="directory to scan, repeatable (default: the user bin dirs)")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--out", default=str(TARGET))
    args = parser.parse_args(argv)

    dirs = [Path(d) for d in (args.dir or _default_dirs())]
    curated = {os.path.realpath(cli.program) for cli in _parse(CONFIG_PATH)}

    entries = scan(dirs, curated=curated)
    text = render(entries)
    if args.dry_run:
        print(text)
        return 0
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(text)
    print(f"wrote {len(entries)} entries to {out}")
    return 0


def _default_dirs() -> list[str]:
    """User-level tool directories only.

    `/usr/bin` alone holds ~1500 programs; at one tool definition each they
    would swamp the prompt and none of them is what "my CLIs" means. The
    system bins FRIDAY needs (files, processes, logs) already have built-in
    tools.
    """
    home = Path.home()
    candidates = [
        home / ".local" / "bin",
        home / ".bun" / "bin",
        home / ".cargo" / "bin",
        home / "bin",
        Path("/usr/local/bin"),
    ]
    return [str(path) for path in candidates if path.is_dir()]


if __name__ == "__main__":
    raise SystemExit(main())
