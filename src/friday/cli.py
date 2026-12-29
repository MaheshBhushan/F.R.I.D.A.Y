"""The `friday` command.

    friday start | stop | restart | status | logs
    friday ask "what branch am i on"
    friday say "the build is green"
    friday doctor
    friday install | uninstall
    friday token

Design notes:

*   Every subcommand exits non-zero on failure, with distinct codes where the
    distinction is useful. This is meant to be scriptable, not just readable.
*   `status` is the only command that is safe to run in a loop, so it is the
    only one that does no work beyond asking.
*   `doctor` exists because this project's real failures were never in the
    Python -- they were a muted device, a leaked PipeWire module renumbering
    everyone's device list, an unexported key, a port already bound. Those are
    invisible from a traceback and obvious from a checklist.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

from rich_argparse import RichHelpFormatter

from friday import daemon, ui
from friday.core.paths import ENV_PATH, PROJECT_ROOT

GREEN, RED, YELLOW, DIM, RESET = (
    "\033[32m",
    "\033[31m",
    "\033[33m",
    "\033[2m",
    "\033[0m",
)


def _colour(enabled: bool):
    if enabled:
        return GREEN, RED, YELLOW, DIM, RESET
    return "", "", "", "", ""


def _tty() -> bool:
    return sys.stdout.isatty() and os.environ.get("NO_COLOR") is None


def _dim(text: str) -> str:
    _, _, _, d, x = _colour(_tty())
    return f"{d}{text}{x}"


def _mark(good: bool | None) -> str:
    g, r, y, _, x = _colour(_tty())
    if good is None:
        return f"{y}·{x}"
    return f"{g}✓{x}" if good else f"{r}✗{x}"


# --------------------------------------------------------------- lifecycle


def cmd_start(args: argparse.Namespace) -> int:
    if args.foreground:
        # Run in-process: no detach, no pidfile, Ctrl-C stops it. This is the
        # form to use when debugging, because the log goes to the terminal
        # instead of into a file you then have to go and read.
        from friday.core.app import main as app_main

        return app_main([])

    existing = daemon.status()
    if existing.running:
        print(f"{_mark(True)} already running (pid {existing.pid}, {existing.supervisor.value})")
        # Attach anyway. "already running" plus a silent prompt is a dead end;
        # what the user wanted was to watch her, and she is watchable.
        return _attach() if not getattr(args, "detach", False) else 0

    if not ui.fancy():
        print(_dim("starting…"), flush=True)
    with ui.spinner("waking her up…"):
        result = daemon.start(timeout=args.timeout)
    if result.healthy:
        info = result.health or {}
        print(
            f"{_mark(True)} friday is up (pid {result.pid}, "
            f"{result.supervisor.value}) — state={info.get('state', '?')}"
        )
        # Attach after the health check, not instead of it: following a log
        # that never appears because startup failed is the least useful thing
        # this command could do.
        return _attach() if not getattr(args, "detach", False) else 0
    if result.running:
        # Up but not answering. Distinguished from "failed to start" because
        # the remedy is different: this one wants the log, not a retry.
        print(f"{_mark(None)} started but not healthy: {result.detail}")
        print("  logs: friday logs -n 40")
        return 3
    print(f"{_mark(False)} failed to start: {result.detail}")
    print("  logs: friday logs -n 40")
    return 1


def cmd_stop(args: argparse.Namespace) -> int:
    with ui.spinner("stopping…"):
        ok, note = daemon.stop(timeout=args.timeout)
    print(f"{_mark(ok)} {note}")
    return 0 if ok else 1


def cmd_restart(args: argparse.Namespace) -> int:
    with ui.spinner("restarting…"):
        result = daemon.restart(timeout=args.timeout)
    if result.healthy:
        print(f"{_mark(True)} restarted (pid {result.pid})")
        return _attach() if not getattr(args, "detach", False) else 0
    print(f"{_mark(False)} restart failed: {result.detail}")
    return 1


def _update_run(command: list[str], root: Path) -> subprocess.CompletedProcess:
    return subprocess.run(
        command, cwd=root, capture_output=True, text=True, timeout=300, check=False
    )


def cmd_update(args: argparse.Namespace) -> int:
    """Fast-forward the checkout, sync locked dependencies, and restart."""
    root = PROJECT_ROOT
    if not (root / ".git").is_dir():
        print(f"{_mark(False)} update requires a git checkout: {root}", file=sys.stderr)
        return 1
    if shutil.which("uv") is None:
        print(
            f"{_mark(False)} uv is required to update dependencies safely",
            file=sys.stderr,
        )
        return 1

    try:
        dirty = _update_run(["git", "status", "--porcelain"], root)
    except (OSError, subprocess.SubprocessError) as exc:
        print(f"{_mark(False)} could not inspect the checkout: {exc}", file=sys.stderr)
        return 1
    if dirty.returncode != 0:
        print(f"{_mark(False)} git status failed: {dirty.stderr.strip()}", file=sys.stderr)
        return 1
    if dirty.stdout.strip():
        print(
            f"{_mark(False)} checkout has uncommitted changes; commit or stash them first",
            file=sys.stderr,
        )
        return 2

    was_running = daemon.status().running
    for command, label in (
        (["git", "pull", "--ff-only"], "git pull"),
        (["uv", "sync", "--frozen"], "dependency sync"),
    ):
        try:
            result = _update_run(command, root)
        except (OSError, subprocess.SubprocessError) as exc:
            print(f"{_mark(False)} {label} failed: {exc}", file=sys.stderr)
            return 1
        if result.stdout.strip():
            print(result.stdout.strip())
        if result.returncode != 0:
            print(
                f"{_mark(False)} {label} failed: {result.stderr.strip()}",
                file=sys.stderr,
            )
            return 1

    if was_running:
        restarted = daemon.restart()
        if not restarted.healthy:
            print(
                f"{_mark(False)} updated, but restart failed: {restarted.detail}",
                file=sys.stderr,
            )
            return 1
        print(f"{_mark(True)} updated and restarted (pid {restarted.pid})")
    else:
        print(f"{_mark(True)} updated; friday was not running")
    return 0


def cmd_status(args: argparse.Namespace) -> int:
    with ui.spinner("checking on her…"):
        st = daemon.status()
        # Mic ownership is the thing most likely to explain "why isn't she
        # answering", so it is worth the extra round trip.
        mic = _call("state") if st.healthy and not args.json else None
    if args.json:
        print(
            json.dumps(
                {
                    "running": st.running,
                    "healthy": st.healthy,
                    "pid": st.pid,
                    "supervisor": st.supervisor.value,
                    "detail": st.detail,
                    "health": st.health,
                },
                indent=2,
            )
        )
        return 0 if st.healthy else 1

    if ui.fancy():
        ui.console.print(ui.status_panel(st, mic))
        return 0 if st.healthy else 1

    print(
        f"{_mark(st.healthy or None if st.running else False)} "
        f"friday: {st.detail}" + (f" (pid {st.pid})" if st.pid else "")
    )
    print(f"  supervisor  {st.supervisor.value}")
    info = st.health
    if not info:
        if st.running:
            print("  gateway     not answering")
        return 0 if st.healthy else 1
    if info.get("ok") is False:
        print(f"  gateway     refused: {(info.get('error') or {}).get('message', '?')}")
        return 1

    print(f"  state       {info.get('state', '?')}")
    print(f"  uptime      {info.get('uptime_s', 0):.0f}s")
    print(f"  voice loop  {'up' if info.get('voice_loop') else 'DOWN'}")
    print(
        f"  turns       {info.get('turns', 0)}"
        + (f" ({info['invalidated']} preempted)" if info.get("invalidated") else "")
    )
    print(f"  clients     {info.get('clients', 0)}")
    for name, value in (info.get("stack") or {}).items():
        print(f"  {name:<11} {value}")
    if mic:
        detail = mic.get("mic_detail") or ""
        print(
            f"  mic         {mic.get('mic', '?')}"
            + (f" — {detail}" if detail and detail != "microphone free" else "")
        )
    return 0 if st.healthy else 1


def _log_command(*, follow: bool, lines: int) -> list | None:
    """The command that emits the active supervisor's log, or None if there
    is no log to read yet."""
    if daemon.supervisor() is daemon.Supervisor.SYSTEMD:
        cmd = [
            "journalctl",
            "--user",
            "-u",
            daemon.UNIT_NAME,
            "-n",
            str(lines),
            "-o",
            "cat",
        ]
        return [*cmd, "-f"] if follow else cmd

    if not daemon.LOG_PATH.exists():
        return None
    cmd = ["tail", "-n", str(lines)]
    if follow:
        cmd.append("-f")
    return [*cmd, str(daemon.LOG_PATH)]


def _tail(*, follow: bool, lines: int) -> int:
    """Stream the log to this terminal, coloured.

    Piped through the colouriser rather than exec'd straight at the terminal
    so the stored form stays plain: the daemon writes into the journal, and
    ANSI escapes committed there would follow the line through every later
    `grep` and `journalctl --grep`.
    """
    from friday.core import logfmt

    cmd = _log_command(follow=follow, lines=lines)
    if cmd is None:
        print(f"no log yet at {daemon.LOG_PATH}", file=sys.stderr)
        return 1

    color = logfmt.enabled()
    if not color:
        # Not a terminal (piped into a file, less, grep). Hand the child our
        # stdout directly: no reformatting, and no Python process sitting in
        # the middle of a pipeline it adds nothing to.
        return subprocess.call(cmd)

    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, text=True, errors="replace", bufsize=1)
    try:
        logfmt.stream_lines(proc.stdout, color=True)
        return proc.wait()
    except KeyboardInterrupt:
        proc.terminate()
        return 0
    finally:
        if proc.stdout is not None:
            proc.stdout.close()


def _attach(lines: int = 12) -> int:
    """Stream the live log until Ctrl-C, which detaches without stopping her.

    A few lines of history rather than none: by the time the health check has
    passed, the interesting part of startup (which wake models loaded, whether
    the gateway bound, whether the voice loop came up) has already scrolled
    past into the journal.
    """
    print(_dim("— streaming; Ctrl-C detaches (she keeps running)"))
    try:
        return _tail(follow=True, lines=lines)
    except KeyboardInterrupt:
        return 0


def cmd_logs(args: argparse.Namespace) -> int:
    try:
        return _tail(follow=args.follow, lines=args.lines)
    except KeyboardInterrupt:
        return 0


def cmd_reap(args: argparse.Namespace) -> int:
    """Unload a leftover echo-cancel module. Used by the unit's ExecStopPost.

    Exists as a subcommand rather than an inline `python -c` in the unit
    because systemd's parser does not survive the nested quoting that would
    need, and a mis-parsed ExecStopPost fails silently -- leaving exactly the
    leak this is here to prevent.
    """
    freed = daemon.reap_echo_cancel()
    if freed:
        print(f"{_mark(True)} freed {freed} leaked echo-cancel module{'s' if freed != 1 else ''}")
    elif not getattr(args, "quiet", False):
        print(f"{_mark(True)} nothing to reap")
    return 0


def _wake_env() -> None:
    """Give a wake diagnostic the daemon's wake settings.

    The daemon reads FRIDAY_WAKE_* from ~/.friday/env and from its unit's
    Environment= (where FRIDAY_WAKE_MODEL lives), the unit winning. Without
    this, `hear` tested `alexa` while she listened for `friday`.
    """
    from friday.core.env import load_env_file

    values = load_env_file()
    try:
        unit = subprocess.run(
            ["systemctl", "--user", "show", "friday", "-p", "Environment", "--value"],
            capture_output=True, text=True, timeout=5,
        ).stdout
    except (OSError, subprocess.SubprocessError):
        unit = ""
    values.update(item.partition("=")[::2] for item in unit.split())
    for key, value in values.items():
        if key.startswith("FRIDAY_WAKE_"):
            os.environ.setdefault(key, value)


def cmd_hear(args: argparse.Namespace) -> int:
    """Live mic probe. Runs in this process, not the daemon's."""
    from friday.voice import wake

    # The probe prints its own report; the event log would interleave
    # wake-init and per-frame lines into the middle of the table.
    os.environ.setdefault("FRIDAY_LOG", "silent")
    _wake_env()
    try:
        models = tuple(args.model) if getattr(args, "model", None) else None
        return asyncio.run(wake.probe(seconds=args.seconds, threshold=args.threshold, models=models))
    except KeyboardInterrupt:
        return 0
    except Exception as exc:  # noqa: BLE001
        print(f"{_mark(False)} probe failed: {exc}", file=sys.stderr)
        return 1


def cmd_tune_wake(args: argparse.Namespace) -> int:
    """Record wake phrases and background, then fit thresholds to them."""
    from friday.voice import wake, wake_tune

    os.environ.setdefault("FRIDAY_LOG", "silent")
    _wake_env()
    folder = wake_tune.TUNE_DIR
    if args.action == "record":
        if args.what is None:
            print(f"{_mark(False)} record what? friday, hey_friday or background", file=sys.stderr)
            return 2
        if daemon.status().running:
            print(f"{_mark(False)} stop FRIDAY first, or she answers every phrase "
                  "you record: friday stop", file=sys.stderr)
            return 2
        if args.what == "background":
            seconds = args.seconds or wake_tune.BACKGROUND_SECONDS
            print(f"Recording {seconds:.0f}s of ordinary background: talk, play music, "
                  "type. Just do not say \"friday\".")
        else:
            seconds = args.seconds or wake_tune.PHRASE_SECONDS
            print(f"Recording {seconds:.0f}s: say \"{wake_tune.PHRASES[args.what]}\" "
                  f"{wake_tune.SAY_TIMES} times, about 3 seconds apart, as you normally would.")
        path = folder / f"{args.what}.wav"
        wake_tune.record(path, seconds)
        print(f"{_mark(True)} saved {path}")
        return 0

    phrase_files = [folder / f"{n}.wav" for n in wake_tune.PHRASES if (folder / f"{n}.wav").exists()]
    background = folder / "background.wav"
    if not phrase_files or not background.exists():
        print(f"{_mark(False)} record first: friday tune-wake record "
              "friday|hey_friday|background", file=sys.stderr)
        return 2
    models = wake.default_models()
    phrases = [wake_tune.score_clip(p, models) for p in phrase_files]
    noise = wake_tune.score_clip(background, models)
    for path, clip in zip(phrase_files, phrases, strict=True):
        found = len(clip.windows)
        note = "" if found == wake_tune.SAY_TIMES else f" (asked for {wake_tune.SAY_TIMES})"
        print(f"{path.name}: {found} phrases found{note}")
    print(f"background.wav: {noise.seconds / 60:.1f} min; loudest model score "
          + ", ".join(f"{n} {s.max(initial=0.0):.2f}" for n, s in noise.scores[False].items()))

    default, per_model = wake.thresholds_from_env(wake.DEFAULT_THRESHOLD)
    options = wake._model_options(None, None)
    current = wake_tune.evaluate(phrases, noise, wake_tune.Setting(
        {n: per_model.get(n, default) for n in noise.scores[False]},
        wake._env_int("FRIDAY_WAKE_HITS", wake.DEFAULT_MIN_HITS, low=1),
        float(options.get("vad_threshold", 0.0)),
        bool(options.get("enable_speex_noise_suppression")),
    ))
    best = wake_tune.search(phrases, noise, current)
    print()
    for label, s in (("current", current), ("tuned", best)):
        print(f"{label:>8}: {s.env()[wake.THRESHOLD_ENV]}  hits={s.hits}  vad={s.vad:g}  "
              f"speex={'on' if s.speex else 'off'}  caught {s.caught}/{s.total}  "
              f"background wakes {s.false_wakes}  margin {s.margin:+.2f}")
    if not args.apply:
        print("\nwrite it with: friday tune-wake analyze --apply")
        return 0
    wake_tune.write_env(best.env())
    print(f"\n{_mark(True)} wrote {', '.join(best.env())} to ~/.friday/env; "
          "restart FRIDAY to use it: friday restart")
    return 0


def cmd_endpoint_test(args: argparse.Namespace) -> int:
    """Run one live STT/VAD/Flux turn without routing or Claude."""
    if daemon.status().running:
        print(
            f"{_mark(False)} stop FRIDAY first so the diagnostic owns the microphone: friday stop",
            file=sys.stderr,
        )
        return 2
    from friday.voice.stt import endpoint_probe

    os.environ["FRIDAY_LOG"] = "debug"
    try:
        return asyncio.run(endpoint_probe())
    except Exception as exc:  # noqa: BLE001
        print(f"{_mark(False)} endpoint test failed: {exc}", file=sys.stderr)
        return 1


# ------------------------------------------------------------- interaction


def _call(method: str, params: dict | None = None, timeout: float = 120.0) -> dict | None:
    """One gateway call. None on any failure -- callers report their own errors."""
    from friday.gateway.client import GatewayClient

    async def _run() -> dict | None:
        client = GatewayClient()
        try:
            await asyncio.wait_for(client.open(), timeout=5.0)
            reply = await client.connect(name="friday-cli")
            if not reply.get("ok"):
                return None
            reply = await client.request(method, params or {}, timeout=timeout)
            return reply.get("result") if reply.get("ok") else {"__error__": reply.get("error", {})}
        except Exception:  # noqa: BLE001
            return None
        finally:
            await client.close()

    try:
        return asyncio.run(_run())
    except Exception:  # noqa: BLE001
        return None


def _require_running() -> bool:
    if daemon.status().running:
        return True
    print(
        f"{_mark(False)} friday is not running — start her with: friday start",
        file=sys.stderr,
    )
    return False


def _call_or_report(method: str, params: dict) -> dict | None:
    """`_call`, printing the failure. None means the error is already reported.

    The common gateway error is a refusal because a call owns the mic, which
    is correct behaviour and deserves a plain explanation, not a stack.
    """
    result = _call(method, params)
    if result is None:
        print(f"{_mark(False)} no answer from the gateway", file=sys.stderr)
        return None
    if "__error__" in result:
        print(f"{_mark(False)} {result['__error__'].get('message')}", file=sys.stderr)
        return None
    return result


def cmd_ask(args: argparse.Namespace) -> int:
    if not _require_running():
        return 2
    text = " ".join(args.text)
    started = time.monotonic()
    with ui.spinner("FRIDAY is thinking…"):
        result = _call_or_report("ask", {"text": text, "speak": args.speak})
    if result is None:
        return 1
    if result.get("error"):
        print(f"{_mark(False)} {result['error']}", file=sys.stderr)
        return 1
    tier = result.get("tier") or "?"
    if ui.fancy():
        ui.console.print(ui.reply_panel(result.get("reply", ""), tier, time.monotonic() - started))
        return 0
    print(f"{_dim(f'[{tier}]')} {result.get('reply', '')}")
    return 0


def cmd_say(args: argparse.Namespace) -> int:
    if not _require_running():
        return 2
    text = " ".join(args.text)
    with ui.spinner("speaking…"):
        said = _call_or_report("say", {"text": text})
    if said is None:
        return 1
    print(f"{_mark(True)} said: {text}")
    return 0


def cmd_smoke(args: argparse.Namespace) -> int:
    from friday.gateway.client import smoke

    return asyncio.run(smoke(args.url, None, ask=args.ask, wait=args.wait))


# ------------------------------------------------------------------ doctor


def cmd_doctor(args: argparse.Namespace) -> int:
    """Check the things that actually break, in the order they break.

    Every item here corresponds to a failure this project has really had. The
    checks are ordered by dependency, so the first ✗ is the one to fix.
    """
    from friday import brain

    sections: list[tuple[str, list[tuple[bool | None, str, str]]]] = []

    def section(title: str) -> None:
        sections.append((title, []))

    def check(label: str, good: bool | None, note: str = "") -> None:
        sections[-1][1].append((good, label, note))

    with ui.spinner("running checks…"):
        # Needed before the audio checks: whether a loaded echo-cancel module
        # is correct or a leak depends entirely on whether FRIDAY is running.
        st = daemon.status()

        section("credentials")
        env_file = ENV_PATH
        check("~/.friday/env exists", env_file.exists(), str(env_file))
        if env_file.exists():
            mode = env_file.stat().st_mode & 0o777
            check("~/.friday/env is 0600", mode == 0o600, f"mode {mode:o}")
        for key in ("DEEPGRAM_API_KEY", brain.BACKEND_KEYS[brain.llm_backend()]):
            present = bool(os.environ.get(key))
            check(
                f"{key} in this shell",
                present or None,
                "" if present else "not exported here (the daemon reads the env file)",
            )

        section("audio")
        default_source = _run_ok(["pactl", "get-default-source"])
        check("pipewire answers", default_source is not None)
        if default_source:
            check(
                "default source is a real input",
                "monitor" not in default_source,
                default_source.split(".")[-1] if default_source else "",
            )
            muted = _run_ok(["pactl", "get-source-mute", default_source])
            check("default source unmuted", muted == "Mute: no", muted or "")
        # Counted in Python, not with `grep -c`: grep exits 1 when the count is
        # zero, so _run_ok() returned None for the healthy case and the check
        # reported a leak precisely when there wasn't one.
        modules = _run_ok(["pactl", "list", "short", "modules"])
        loaded = modules is not None and "module-echo-cancel" in modules
        # A lingering echo-cancel module renumbers every application's device
        # list, which is what silently broke Chrome and VoiceWin for nine days.
        # But FRIDAY loads it on demand herself, so it is only a *leak* when she
        # is not running -- flagging her own working module would train the
        # user to ignore this line, which is worse than not checking at all.
        if st.running:
            check(
                "echo-cancel module",
                None if loaded else True,
                "loaded on demand by friday (expected)" if loaded else "not currently needed",
            )
        else:
            check(
                "no leaked echo-cancel module",
                not loaded,
                ""
                if not loaded
                else "friday is stopped, so this is a leak — unload it: "
                "pactl unload-module module-echo-cancel",
            )

        section("gateway")
        from friday.gateway.auth import TOKEN_PATH as token

        if token.exists():
            mode = token.stat().st_mode & 0o777
            check("token file is 0600", mode == 0o600, f"mode {mode:o}")
        else:
            check("token file", None, "not created yet (minted on first start)")
        check("daemon running", st.running or None, st.detail)
        if st.running:
            refusal = (st.health or {}).get("error") if (st.health or {}).get("ok") is False else None
            check(
                "gateway healthy",
                st.healthy,
                ""
                if st.healthy
                else f"refused: {refusal.get('message', '?')}"
                if refusal
                else "up but not answering; see: friday logs",
            )
            if st.healthy:
                check(
                    "voice loop up",
                    bool(st.health.get("voice_loop")),
                    ""
                    if st.health.get("voice_loop")
                    else "usually a missing credential; see: friday logs",
                )

        section("supervisor")
        who = daemon.supervisor()
        check(
            f"managed by {who.value}",
            None,
            "install the unit with: friday install"
            if who is daemon.Supervisor.DIRECT
            else daemon.UNIT_NAME,
        )

    problems = sum(1 for _, rows in sections for good, _, _ in rows if good is False)
    if ui.fancy():
        ui.console.print(ui.checks_table(sections))
        ui.console.print(ui.verdict(problems))
        return 1 if problems else 0

    for title, rows in sections:
        print(title)
        for good, label, note in rows:
            print(f"  {_mark(good)} {label}" + (f"  {_dim(note)}" if note else ""))
    print()
    if problems:
        print(f"{_mark(False)} {problems} problem(s) found")
        return 1
    print(f"{_mark(True)} no problems found")
    return 0


def _run_ok(cmd: list[str]) -> str | None:
    try:
        result = subprocess.run(cmd, capture_output=True, text=True, timeout=5.0, check=False)
    except (OSError, subprocess.SubprocessError):
        return None
    return result.stdout.strip() if result.returncode == 0 else None


# ----------------------------------------------------------------- install

UNIT_DIR = Path.home() / ".config" / "systemd" / "user"

# Installed alongside the service by `friday install`; the timer enables itself.
CONSOLIDATE_UNITS = ("friday-consolidate.service", "friday-consolidate.timer")
TIMER_NAME = "friday-consolidate.timer"


def render_unit(template: str, root: Path) -> str:
    """Fill the unit template's `@ROOT@` / `@ROOT_URI@` placeholders.

    `@ROOT@` is quoted in the template wherever systemd splits on whitespace
    (Exec*, RequiresMountsFor), so a checkout path with spaces survives.
    `@ROOT_URI@` is the percent-encoded form for `Documentation=`, with `%`
    doubled because systemd treats a lone `%` as a specifier."""
    from urllib.parse import quote

    if "@ROOT@" not in template:
        raise ValueError("unit template has no @ROOT@ placeholder")
    uri = quote(str(root)).replace("%", "%%")
    return template.replace("@ROOT_URI@", uri).replace("@ROOT@", str(root))


def cmd_install(args: argparse.Namespace) -> int:
    root = PROJECT_ROOT
    source = root / "deploy" / "friday.service"
    if not source.exists():
        print(f"{_mark(False)} unit template not found at {source}", file=sys.stderr)
        return 1
    # Hand over cleanly. Installing the unit changes who owns the lifecycle, so
    # a daemon started in direct mode would become invisible to every later
    # `friday` command while still holding the microphone -- and systemd would
    # then start a second one that could not open it.
    before = daemon.status()
    if before.running and before.supervisor is daemon.Supervisor.DIRECT:
        ok, note = daemon.stop()
        print(f"{_mark(ok)} stopped the direct-mode daemon first ({note})")
        if not ok:
            print("  refusing to install while it is still running", file=sys.stderr)
            return 1

    UNIT_DIR.mkdir(parents=True, exist_ok=True)
    target = UNIT_DIR / daemon.UNIT_NAME
    target.write_text(render_unit(source.read_text(), root))
    print(f"{_mark(True)} installed {target}")

    # The daily memory-consolidation timer ships with the service: retrieval
    # keeps five episodic rows, so without the fold the store grows past what
    # any text match can reach.
    templates = [root / "deploy" / name for name in CONSOLIDATE_UNITS]
    timer = all(t.exists() for t in templates)
    if timer:
        for template in templates:
            text = template.read_text()
            if template.name != TIMER_NAME:  # the timer names no path
                text = render_unit(text, root)
            (UNIT_DIR / template.name).write_text(text)
            print(f"{_mark(True)} installed {UNIT_DIR / template.name}")

    if subprocess.call(["systemctl", "--user", "daemon-reload"]) != 0:
        return 1
    if timer:
        subprocess.call(["systemctl", "--user", "enable", "--now", TIMER_NAME])
    if args.now:
        # enable --now both starts it and makes it survive a reboot. Doing one
        # without the other is the classic "it worked until I rebooted".
        code = subprocess.call(["systemctl", "--user", "enable", "--now", daemon.UNIT_NAME])
        if code != 0:
            print(f"{_mark(False)} enable failed; try: friday logs", file=sys.stderr)
            return code
        print(f"{_mark(True)} enabled and started")
    else:
        print(f"  start it with: systemctl --user enable --now {daemon.UNIT_NAME}")
    return 0


def cmd_uninstall(args: argparse.Namespace) -> int:
    subprocess.call(["systemctl", "--user", "disable", "--now", daemon.UNIT_NAME])
    subprocess.call(["systemctl", "--user", "disable", "--now", TIMER_NAME])
    target = UNIT_DIR / daemon.UNIT_NAME
    if target.exists():
        target.unlink()
        print(f"{_mark(True)} removed {target}")
    for name in CONSOLIDATE_UNITS:
        path = UNIT_DIR / name
        if path.exists():
            path.unlink()
            print(f"{_mark(True)} removed {path}")
    subprocess.call(["systemctl", "--user", "daemon-reload"])
    return 0


def cmd_token(args: argparse.Namespace) -> int:
    from friday.gateway import auth as gauth

    if args.rotate:
        # Rotation invalidates every connected client, so say so rather than
        # letting the user discover it when their phone stops working.
        path = gauth.TOKEN_PATH
        if path.exists():
            path.unlink()
        token = gauth.load_or_create_token()
        print(f"{_mark(True)} rotated; restart friday for it to take effect")
        print(token)
        return 0
    print(gauth.load_or_create_token())
    return 0


def cmd_stats(args: argparse.Namespace) -> int:
    """Latency percentiles from the spans log. Percentiles only, never means:
    a voice assistant is judged by its tail, and averages hide it."""
    from friday.scripts import percentiles

    path = Path(args.path) if args.path else percentiles.DEFAULT_SPANS_PATH
    records = percentiles.filter_records(
        percentiles.load_records(path), kind=args.kind, last=args.last
    )
    if not records:
        print(f"{_mark(None)} no turns recorded" + (f" for kind={args.kind}" if args.kind else "") + f" in {path}")
        return 0
    summary = percentiles.summarize(records)
    if args.json:
        print(json.dumps(summary, indent=2))
    elif ui.fancy():
        ui.console.print(ui.stats_tables(summary))
    else:
        print(percentiles.format_table(summary))
    return 0


# -------------------------------------------------------------------- parser


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="friday",
        description="FRIDAY voice assistant. Run `friday` alone for the dashboard.",
        epilog="Run `friday doctor` first when something is wrong.",
        formatter_class=RichHelpFormatter,
    )
    sub = parser.add_subparsers(dest="command", metavar="<command>")

    p = sub.add_parser("start", help="start the daemon")
    p.add_argument(
        "--foreground",
        "-f",
        action="store_true",
        help="run in this terminal instead of detaching",
    )
    p.add_argument("--timeout", type=float, default=daemon.START_TIMEOUT_S)
    # Streaming is the default. Starting a voice assistant and being handed
    # back a silent prompt tells you nothing about whether she can hear you;
    # the log is the only feedback there is. Ctrl-C detaches, it does not stop.
    p.add_argument(
        "--detach",
        "-d",
        action="store_true",
        help="start and return to the prompt instead of streaming",
    )
    p.set_defaults(func=cmd_start)

    p = sub.add_parser("stop", help="stop the daemon")
    p.add_argument("--timeout", type=float, default=daemon.STOP_TIMEOUT_S)
    p.set_defaults(func=cmd_stop)

    p = sub.add_parser("restart", help="stop then start")
    p.add_argument("--timeout", type=float, default=daemon.START_TIMEOUT_S)
    p.add_argument(
        "--detach",
        "-d",
        action="store_true",
        help="return to the prompt instead of streaming",
    )
    p.set_defaults(func=cmd_restart)

    p = sub.add_parser("update", help="pull updates, sync dependencies, and restart")
    p.set_defaults(func=cmd_update)

    p = sub.add_parser("status", help="is she up, and is she well?")
    p.add_argument("--json", action="store_true")
    p.set_defaults(func=cmd_status)

    p = sub.add_parser("logs", help="tail the daemon log")
    p.add_argument("-n", "--lines", type=int, default=40)
    p.add_argument("-f", "--follow", action="store_true")
    p.set_defaults(func=cmd_logs)

    p = sub.add_parser("ask", help="run one turn from text")
    p.add_argument("text", nargs="+")
    p.add_argument("--speak", action="store_true", help="also say it out loud")
    p.set_defaults(func=cmd_ask)

    p = sub.add_parser("say", help="speak text out loud")
    p.add_argument("text", nargs="+")
    p.set_defaults(func=cmd_say)

    p = sub.add_parser("smoke", help="staged health check")
    from friday.gateway.client import DEFAULT_URL

    p.add_argument("--url", default=DEFAULT_URL)
    p.add_argument("--ask", metavar="TEXT")
    p.add_argument(
        "--wait",
        type=float,
        default=0.0,
        metavar="SECONDS",
        help="poll for the gateway to come up first",
    )
    p.set_defaults(func=cmd_smoke)

    p = sub.add_parser("doctor", help="check the things that actually break")
    p.set_defaults(func=cmd_doctor)

    p = sub.add_parser("install", help="install the systemd user unit")
    p.add_argument("--now", action="store_true", help="also enable and start it")
    p.set_defaults(func=cmd_install)

    p = sub.add_parser("uninstall", help="remove the systemd user unit")
    p.set_defaults(func=cmd_uninstall)

    p = sub.add_parser("reap", help="unload a leaked echo-cancel module")
    p.add_argument("--quiet", "-q", action="store_true")
    p.set_defaults(func=cmd_reap)

    p = sub.add_parser("hear", help="live mic probe: input level + wake score")
    p.add_argument("--seconds", type=float, default=20.0)
    p.add_argument("--threshold", type=float, default=None)
    p.add_argument(
        "--model",
        action="append",
        metavar="NAME_OR_PATH",
        help="wake model to test (repeatable); a path works too, so "
        "a freshly trained model can be tried before install",
    )
    p.set_defaults(func=cmd_hear)

    p = sub.add_parser("tune-wake", help="fit wake thresholds to your mic and room")
    p.add_argument("action", choices=("record", "analyze"))
    p.add_argument("what", nargs="?", choices=("friday", "hey_friday", "background"))
    p.add_argument("--seconds", type=float, default=None)
    p.add_argument("--apply", action="store_true", help="write the result to ~/.friday/env")
    p.set_defaults(func=cmd_tune_wake)

    p = sub.add_parser("endpoint-test", help="diagnose one VAD/Flux turn without the LLM")
    p.set_defaults(func=cmd_endpoint_test)

    p = sub.add_parser("stats", help="latency percentiles per stage from the spans log")
    p.add_argument("--kind", choices=("reflex", "state_query", "reasoning"), help="only this turn kind")
    p.add_argument("--last", type=int, metavar="N", help="only the most recent N turns")
    p.add_argument("--json", action="store_true")
    p.add_argument("--path", help="spans file (default ~/.friday/spans.jsonl)")
    p.set_defaults(func=cmd_stats)

    from friday import comparison

    comparison.add_parser(sub)
    from friday import backend_comparison

    backend_comparison.add_parser(sub)

    p = sub.add_parser("token", help="print the gateway token")
    p.add_argument("--rotate", action="store_true")
    p.set_defaults(func=cmd_token)

    # Every subcommand, including the ones other modules register, gets the
    # same coloured help as the top level.
    for subparser in sub.choices.values():
        subparser.formatter_class = RichHelpFormatter
    return parser


def cmd_home(parser: argparse.ArgumentParser) -> int:
    """`friday` with no command: banner, live status and the command map."""
    if not ui.fancy():
        parser.print_help()
        return 0
    with ui.spinner("checking on her…"):
        st = daemon.status()
        mic = _call("state") if st.healthy else None
    ui.console.print(ui.home(st, mic))
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        if args.command is None:
            return cmd_home(parser)
        return args.func(args)
    except KeyboardInterrupt:
        return 130


if __name__ == "__main__":
    raise SystemExit(main())
