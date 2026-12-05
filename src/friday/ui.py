"""Terminal presentation for the `friday` command.

Rich panels, tables and spinners when stdout is a terminal; the old plain,
line-oriented text when it is piped, so scripts and tests read stable output.
Rich honours NO_COLOR and narrow terminals on its own.
"""

from __future__ import annotations

import contextlib
from collections.abc import Iterator

from rich import box
from rich.align import Align
from rich.console import Console, Group, RenderableType
from rich.markup import escape
from rich.panel import Panel
from rich.table import Table
from rich.text import Text
from rich.theme import Theme

THEME = Theme(
    {
        "ok": "bold green",
        "bad": "bold red",
        "warn": "bold yellow",
        "muted": "grey58",
        "key": "grey66",
        "accent": "bold #ffb000",
        "brand": "bold #ff8a00",
        "cmd": "bold #5fd7ff",
    }
)

console = Console(theme=THEME, highlight=False)
err = Console(theme=THEME, highlight=False, stderr=True)

# ANSI Shadow lettering; each row gets one step of a gold-to-red gradient.
_BANNER = (
    "███████╗██████╗ ██╗██████╗  █████╗ ██╗   ██╗",
    "██╔════╝██╔══██╗██║██╔══██╗██╔══██╗╚██╗ ██╔╝",
    "█████╗  ██████╔╝██║██║  ██║███████║ ╚████╔╝ ",
    "██╔══╝  ██╔══██╗██║██║  ██║██╔══██║  ╚██╔╝  ",
    "██║     ██║  ██║██║██████╔╝██║  ██║   ██║   ",
    "╚═╝     ╚═╝  ╚═╝╚═╝╚═════╝ ╚═╝  ╚═╝   ╚═╝   ",
)
_GRADIENT = ("#ffd000", "#ffb000", "#ff9000", "#ff6a00", "#f04a24", "#d0303a")

# Grouped the way you reach for them, not alphabetically.
COMMANDS: tuple[tuple[str, tuple[tuple[str, str], ...]], ...] = (
    ("Talk", (
        ("ask", "run one turn from text  [muted](--speak to hear it)[/]"),
        ("say", "speak a line out loud"),
        ("hear", "live mic level and wake-word score"),
    )),
    ("Run", (
        ("start", "start her and stream the log"),
        ("stop", "stop the daemon"),
        ("restart", "stop, then start"),
        ("status", "is she up, and is she well?"),
        ("logs", "show the log  [muted](-f to follow)[/]"),
    )),
    ("Diagnose", (
        ("doctor", "check the things that actually break"),
        ("stats", "latency percentiles per stage"),
        ("smoke", "staged gateway health check"),
        ("endpoint-test", "one VAD/Flux turn, no LLM"),
    )),
    ("Setup", (
        ("install", "install the systemd user unit"),
        ("update", "pull, sync dependencies, restart"),
        ("token", "print or rotate the gateway token"),
    )),
)


def fancy() -> bool:
    """Whether to draw rich output (stdout is a terminal)."""
    return console.is_terminal


def mark(good: bool | None) -> str:
    """✓ / ✗ / · as rich markup."""
    if good is None:
        return "[warn]·[/]"
    return "[ok]✓[/]" if good else "[bad]✗[/]"


def dot(good: bool | None) -> str:
    if good is None:
        return "[warn]●[/]"
    return "[ok]●[/]" if good else "[bad]●[/]"


def banner() -> RenderableType:
    art = Text()
    for row, colour in zip(_BANNER, _GRADIENT, strict=True):
        art.append(row + "\n", style=f"bold {colour}")
    art.append("Fast Responsive Intelligent Desktop Agent for You", style="muted italic")
    return Align.left(art)


def duration(seconds: float) -> str:
    seconds = int(seconds)
    if seconds < 60:
        return f"{seconds}s"
    minutes, seconds = divmod(seconds, 60)
    if minutes < 60:
        return f"{minutes}m {seconds:02d}s"
    hours, minutes = divmod(minutes, 60)
    if hours < 24:
        return f"{hours}h {minutes:02d}m"
    days, hours = divmod(hours, 24)
    return f"{days}d {hours}h"


def status_panel(status, mic: dict | None) -> Panel:
    """The `friday status` card. `status` is a daemon.Status."""
    info = status.health or {}
    refused = info.get("ok") is False
    grid = Table.grid(padding=(0, 2))
    grid.add_column(style="key", justify="right")
    grid.add_column()

    if not status.running:
        headline = f"{dot(False)} [bad]offline[/]"
    elif status.healthy:
        headline = f"{dot(True)} [ok]online[/]"
    else:
        headline = f"{dot(None)} [warn]running, not answering[/]"
    pid = f" · pid {status.pid}" if status.pid else ""
    grid.add_row("friday", f"{headline}  [muted]{escape(status.supervisor.value)}{pid}[/]")

    if refused:
        message = (info.get("error") or {}).get("message", "refused")
        grid.add_row("gateway", f"[bad]refused[/] [muted]{escape(message)}[/]")
    elif status.healthy:
        voice = "[ok]up[/]" if info.get("voice_loop") else "[bad]DOWN[/] [muted]see: friday logs[/]"
        grid.add_row("state", f"[accent]{escape(str(info.get('state', '?')))}[/]")
        grid.add_row("voice loop", voice)
        if mic:
            detail = mic.get("mic_detail") or ""
            extra = f" [muted]— {escape(detail)}[/]" if detail and detail != "microphone free" else ""
            grid.add_row("mic", f"{escape(str(mic.get('mic', '?')))}{extra}")
        turns = f"{info.get('turns', 0)}"
        if info.get("invalidated"):
            turns += f" [muted]({info['invalidated']} preempted)[/]"
        grid.add_row("uptime", f"{duration(info.get('uptime_s', 0))}   [key]turns[/] {turns}"
                     f"   [key]clients[/] {info.get('clients', 0)}")
        stack = info.get("stack") or {}
        if stack:
            grid.add_row("", "")
            for name in ("brain", "hearing", "voice", "wake"):
                if name in stack:
                    grid.add_row(name, f"[cmd]{escape(stack[name])}[/]")
    elif status.running:
        grid.add_row("gateway", "[warn]not answering[/] [muted]see: friday logs[/]")
    else:
        grid.add_row("", "[muted]start her with[/] [cmd]friday start[/]")

    colour = "green" if status.healthy else ("red" if not status.running or refused else "yellow")
    return Panel(grid, title="[brand]F.R.I.D.A.Y[/]", title_align="left",
                 border_style=colour, box=box.ROUNDED, padding=(1, 2), expand=False)


def commands_table() -> Table:
    table = Table.grid(padding=(0, 3))
    table.add_column(style="accent", justify="right", no_wrap=True)
    table.add_column(style="cmd", no_wrap=True)
    table.add_column()
    for group, rows in COMMANDS:
        for index, (name, about) in enumerate(rows):
            table.add_row(group if index == 0 else "", name, about)
        table.add_row("", "", "")
    return table


def home(status, mic: dict | None) -> RenderableType:
    return Group(
        banner(),
        Text(),
        status_panel(status, mic),
        Text(),
        commands_table(),
        Text.from_markup("[muted]friday <command> --help for options · "
                         "friday doctor when something is wrong[/]"),
    )


def reply_panel(text: str, tier: str, seconds: float) -> Panel:
    colour = {"reasoning": "#ff9000", "state_query": "cyan", "reflex": "green"}.get(tier, "white")
    return Panel(
        Text(text or "(no reply)"),
        title=f"[brand]FRIDAY[/] [muted]·[/] [{colour}]{escape(tier)}[/]",
        title_align="left",
        subtitle=f"[muted]{seconds:.1f}s[/]",
        subtitle_align="right",
        border_style=colour,
        box=box.ROUNDED,
        padding=(0, 1),
        width=min(console.width, 88),
    )


def checks_table(sections: list[tuple[str, list[tuple[bool | None, str, str]]]]) -> Table:
    table = Table(box=box.SIMPLE_HEAD, show_edge=False, pad_edge=False, expand=False)
    table.add_column("", width=1)
    table.add_column("check")
    table.add_column("detail", style="muted")
    for index, (title, rows) in enumerate(sections):
        if index:
            table.add_row("", "", "")
        table.add_row("", f"[accent]{escape(title)}[/]", "")
        for good, label, note in rows:
            table.add_row(mark(good), escape(label), escape(note))
    return table


def verdict(problems: int) -> Panel:
    if problems:
        body = f"[bad]✗ {problems} problem{'s' if problems != 1 else ''} found[/]"
        return Panel(body, border_style="red", box=box.ROUNDED, expand=False)
    return Panel("[ok]✓ no problems found[/]", border_style="green", box=box.ROUNDED, expand=False)


def stats_tables(summary: dict) -> Group:
    def ms(value) -> str:
        return "[muted]--[/]" if value is None else f"{value:,.0f}"

    def table(title: str, rows: list[dict]) -> Table:
        out = Table(title=title, title_justify="left", title_style="accent",
                    box=box.SIMPLE_HEAVY, header_style="bold")
        out.add_column("stage" if title == "stages" else "name")
        for column in ("count", "p50 ms", "p90 ms", "p99 ms"):
            out.add_column(column, justify="right")
        for row in rows:
            p99 = row["p99_ms"]
            slow = p99 is not None and p99 > 3000
            out.add_row(escape(row["name"]), str(row["count"]), ms(row["p50_ms"]),
                        ms(row["p90_ms"]), f"[bad]{ms(p99)}[/]" if slow else ms(p99))
        return out

    kinds = "  ".join(f"[cmd]{escape(k)}[/] {n}" for k, n in sorted(summary["kinds"].items()))
    parts: list[RenderableType] = [
        Text.from_markup(f"[brand]{summary['turns']} turns[/]  {kinds}"),
        table("stages", summary["stages"]),
        table("derived deltas", summary["deltas"]),
    ]
    if summary.get("durations"):
        parts.append(table("accumulated durations", summary["durations"]))
    return Group(*parts)


@contextlib.contextmanager
def spinner(message: str) -> Iterator[None]:
    """A spinner on a terminal; nothing at all when piped."""
    if not fancy():
        yield
        return
    with console.status(f"[accent]{message}[/]", spinner="dots12", spinner_style="brand"):
        yield
