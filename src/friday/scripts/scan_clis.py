"""Write `clis.generated.toml`: every executable on PATH FRIDAY may drive.

Hand-writing a registry entry per tool was the bottleneck: 10 curated CLIs
against ~90 installed. This walks the PATH, asks each program for `--help`,
keeps the one-line description it prints, and writes the registry that
`friday.tools.clis.load` reads *after* the hand-written file -- so curation is
never overwritten, and a tool the scan misses can still be added by hand.

    .venv/bin/python -m friday.scripts.scan_clis --dry-run
    .venv/bin/python -m friday.scripts.scan_clis           # writes the file

Risk defaults to `machine_modifying` unless the name is in READ_ONLY: a wrong
`read_only` runs something unattended, a wrong `machine_modifying` only asks.
"""

from __future__ import annotations

import argparse
import contextlib
import os
import re
import shutil
import signal
import subprocess
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from friday.tools.clis import CONFIG_PATH, _NAME_RE, _generated_path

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

# GUI launchers, only reached by a `--dir /usr/bin` scan: `steam --help` boots
# the whole pressure-vessel runtime and puts a zenity error dialog on screen
# when the container cannot open X. Their `.desktop` entries already reach them
# through `open_app`.
SKIP_GUI = frozenset("steam steam_msg.sh")

# Backup copies, shell fragments and lock files in a bin dir.
_SKIP_SUFFIX = (".sh", ".lock")


def _skip_name(name: str) -> bool:
    return (
        name in SKIP
        or name in SKIP_GUI
        or name.startswith("__")
        or name.startswith(".")
        or name.endswith(_SKIP_SUFFIX)
        or ".bak-" in name
    )

# Tools whose output carries mail, messages or session transcripts.
PRIVATE = frozenset({"inboxkit", "inboxkit-app", "thd", "thd-mail-alerts", "li", "tg", "later", "dejavu", "deja"})
# Tools that send or publish as the user on some subcommand.
SENDS = {
    "thd": ["mail send", "mail reply", "mail forward", "ilearn submit"],
    "li": ["send", "post", "comment", "repost", "connect", "accept"],
    "inboxkit": ["send"],
    "tg": ["send"],
    "docshare": ["upload"],
    "later": ["add"],
}
# Read-only by construction.
READ_ONLY = frozenset("""
dejavu deja claude-limits d1-usage-monitor herdr kaggle jp np nyx-feed reel
savevault see shipwatch status steam steam-status torrents qb torrents-status
docshare gm graveyard ev pulp
""".split())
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


def _describe(program: Path) -> str:
    """The useful first lines of `--help` (stdout, else stderr), or "".

    More than one line on purpose: a bare description makes the model call
    `cli_help` to learn the subcommands, and that costs a tool round. Usage
    lines are dropped, subcommand lines are kept.
    """
    env = {**os.environ, "NO_COLOR": "1", "TERM": "dumb", "COLUMNS": "80"}
    # Own session, killed as a group on timeout: some programs daemonise on
    # `--help` (healthd leaves a bash wrapper running with ppid 1) and would
    # otherwise sit there for the rest of the login session.
    try:
        proc = subprocess.Popen(
            [str(program), "--help"],
            stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, errors="replace",
            env=env, stdin=subprocess.DEVNULL, start_new_session=True,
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
    candidates = {n: p for n, p in _candidates(dirs).items() if n not in curated}
    # Each probe can block for HELP_TIMEOUT, so run them together: serially the
    # ~90 programs cost over a minute, mostly waiting on the ones that start a
    # TUI instead of printing help.
    with ThreadPoolExecutor(max_workers=12) as pool:
        described = dict(zip(candidates, pool.map(_describe, candidates.values())))

    entries = {}
    for name, about in described.items():
        entries[name] = {
            # A tool that prints no help is still a tool: name it so the model
            # can find and probe it, and say so rather than inventing prose.
            "about": about or f"{name}: no help text; call cli_help for usage",
            "risk": "read_only" if name in READ_ONLY else "machine_modifying",
            "private": name in PRIVATE,
            "sends": SENDS.get(name, []),
            "deny": DENY.get(name, []),
        }
    return entries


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
                        help="PATH directory to scan (default: PATH plus ~/.local/bin, ~/.bun/bin)")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--out", default=str(TARGET))
    args = parser.parse_args(argv)

    dirs = [Path(d) for d in (args.dir or _default_dirs())]
    curated = set()
    from friday.tools.clis import _parse
    curated = {cli.name for cli in _parse(CONFIG_PATH)}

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
