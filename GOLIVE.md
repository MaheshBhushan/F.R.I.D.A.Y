# FRIDAY — operational notes

Latency percentiles and the ack bank:

```sh
.venv/bin/python -m friday.scripts.render_acks --engine aura   # re-render the ack bank
.venv/bin/python -m friday.scripts.bench_ack
.venv/bin/python src/friday/scripts/percentiles.py             # percentiles, never averages
```

## Speaking indicator (added 2026-08-22)

`src/friday/voice/indicator.py`. Four states -- `idle ○`, `listening ◉`,
`thinking ◌`, `talking ◆` -- published two ways:

* an in-place ANSI status line on stderr (only when stderr is a tty)
* a one-word state file at `~/.friday/status`, written atomically

Not a Qt/GTK tray icon: that needs its own event loop inside a single-asyncio-loop
process and would be invisible on a headless/SSH run. Disable with `FRIDAY_INDICATOR=0`.

Wired at: `capture_loop` (LISTENING on detection), `brain.complete` (THINKING),
`tts.TTSSpeaker.speak` (TALKING, reset in `finally`), `ack.play_ack` (TALKING).

Two placement constraints, both deliberate:

* The transition in `ack.play_ack` is around the stream, never inside the
  PortAudio callback -- that runs on the audio thread, where a file write can
  cause a dropout.
* LISTENING is set in `capture_loop`, not in `feed_chunk`, because `run_bench()`
  times `feed_chunk` for the wake-latency gate.

Measured: `set_state` costs 0.067ms p50 / 0.222ms p99. Live ack run showed
`idle -> talking` at t+0.183s and back to `idle` at t+0.948s, matching the
0.765s clip. 248 tests still pass.

External widget hook:

    # waybar custom module / tmux status / Plasma command plasmoid
    cat ~/.friday/status

## The assembled loop (2026-08-22)

`src/friday/loop.py` -- `VoiceLoop`. Wake -> STT -> route -> ack -> brain -> TTS
in one process. `core/app.py`'s `voice_loop` placeholder now runs it.

    set -a; . ~/.friday/env; set +a
    friday/.venv/bin/python -m friday.loop                 # live mic
    friday/.venv/bin/python -m friday.loop --text "..."    # skip wake+STT
    friday/.venv/bin/python -m friday.loop --text "..." --no-speak

### Barge-in

Saying the wake word during playback hard-preempts her. Interrupting with other
phrases would need a live STT stream while she speaks -- full duplex, which is
not built.

## Audio Resource Manager (2026-08-22)

`src/friday/audio/` -- deliberately NOT inside `friday.voice`. The voice modules
consume audio; this package decides who may hold a device. Intended home for
mic ownership, speaker routing, Bluetooth/headset switching,
call detection and listening state.

    python -m friday.audio.manager      # tiers + who is capturing right now

### Priority tiers (lower wins)

    P0  system / emergency capture
    P1  calls and meetings          zoom, teams, discord, slack, browsers
    P2  explicit recording          obs, audacity, ffmpeg, parecord
    P3  other interactive apps      <- unknown applications land here
    P4  FRIDAY

Unknown apps get P3 and still preempt: FRIDAY is least-privileged by design.
Browsers sit at P1, not P3, because a browser holding the mic is in practice a
call. Override via `~/.friday/mic-priority.json`, e.g. `{"obs": 1}`; setting an
app to 4 lets FRIDAY keep listening alongside it.

### State machine

    AVAILABLE -> FRIDAY_LISTENING -> PREEMPTING -> SUSPENDED -> AVAILABLE -> ...

PREEMPTING invalidates the in-flight turn, stops speech, closes the stream and
drops retained audio. Preemption is immediate: the higher-priority app never
waits for FRIDAY to finish, and FRIDAY never fights for or retries acquisition
-- she waits to be told the mic is free. The 5s re-check is read-only insurance
against a dead `pactl subscribe`, never an acquisition attempt.

SUSPENDED is genuinely deaf, not "listening locally but not uploading": the
capture stream is closed, so no wake-word inference runs and no STT stream
exists, and `on_forget` clears the wake-word pre-roll ring. A rolling 1.5s
buffer of the room kept while someone else is on a call is exactly what a voice
assistant must not do.

`manager.capture()` owns the stream and simply stops producing frames across a
suspension, so `_pump` needs no knowledge of ownership. FRIDAY's mic subsystem
is disposable; brain, memory, world state and coding agents run untouched.

### Two consequences worth stating

* **An interrupted utterance is discarded, never resumed.** "Friday, tell Codex
  to delete the old..." must not complete itself after a 20-minute call.
  Conversation context and memory survive; that turn does not, and it is not
  written to memory.
* **Preemption stops speech too.** If a call owns the microphone, anything
  FRIDAY says out loud is picked up and transmitted into that call, so being
  deaf is not enough -- she is silenced as well.

Failure mode is deliberately fail-OPEN: if `pactl` is missing or broken, FRIDAY
keeps listening. Being stranded permanently deaf is the worse outcome and much
harder to diagnose.

### Still in `voice/`, not moved

`voice/devices.py` (speaker/mic pinning, `PULSE_SINK`/`PULSE_SOURCE`) belongs
under `audio/` by this design but was left in place: moving it is churn with no
behaviour change, and the manager already calls it.

## Test watchdog

`tests/conftest.py` -- autouse SIGALRM, 60s default, `FRIDAY_TEST_TIMEOUT`
overrides (0 disables). SIGALRM rather than a plugin: no new dependency, and it
fires even when the main thread is blocked in C (`waitpid`, `read`, PortAudio),
which is exactly where the hangs that matter happen. A thread-based timer cannot
interrupt those. The slowest legitimate test here is 8.35s, so 60s catches hangs
without policing performance.

A test blocked in `waitpid` fails in 3.07s instead of hanging, and
`tests/test_watchdog_selfcheck.py` keeps that guarantee honest by running pytest
in a bounded child on a deliberately hanging test.

## Gateway harness

Before this, "running FRIDAY" meant a foreground process on a tty, and the only
way to ask her anything was to speak. Three ordinary things were impossible:
checking liveness without watching a terminal, driving a turn from a script,
and running under a supervisor while still being able to observe her.

The gateway is one WebSocket control plane in front of the voice loop, modelled
on openclaw's: explicit `connect` handshake, protocol negotiated as a *range*
so client and daemon upgrade independently, token auth with a per-peer failure
brake, and unsolicited events pushed to connected clients.

    python -m friday                      # daemon: voice + gateway
    python -m friday.gateway --smoke      # staged health check
    python -m friday.gateway --method state

The voice loop is a **sibling** of the gateway, not a child. A client storm
cannot stall a turn, and a crashed gateway does not take the microphone down
with it. `health` reports `ok` and `voice_loop` as separate facts, because the
gateway being fine while the loop is down is exactly what a missing credential
looks like — collapsing them into one boolean makes it undiagnosable.

### Methods

| method | purpose |
|---|---|
| `connect` | handshake; negotiates protocol, authenticates |
| `health` | uptime, state, `voice_loop`, turn and invalidation counts |
| `state` | indicator state, mic state, who holds the mic |
| `mic.owners` | live priority-tier listing of mic owners |
| `spans.recent` | recent turn records (bounded 1..200) |
| `say` | speak text; refused while a higher-priority app holds the mic |
| `ask` | run a full turn from text — routing, brain and TTS, no microphone |
| `shell` / `shell.kill` | run a command as the user, streaming its output; stop it |
| `voice.hold` | make the laptop's voice loop drop its turns for `seconds`; 0 releases |

`ask` is what makes the loop testable end to end without a human in the room.

### Staged exit codes

The smoke harness fails with a distinct code per stage, in dependency order, so
the *first* non-zero code is always the root cause rather than a symptom:

    0 pass   2 socket unreachable   3 connect rejected
    4 health failed   5 state failed   6 ask failed

### Security

Binds `127.0.0.1` only. This process holds Deepgram and Anthropic keys and can
run tools, so there is no anonymous mode even on loopback — a default-open
localhost port is reachable from every process on the box, including a browser
tab via DNS rebinding. The token is 256 bits in a 0600 file rather than an
environment variable, because env vars leak through `/proc/<pid>/environ`,
which FRIDAY's own `read_file` tool already refuses for this reason. Comparison
is constant-time and wrong guesses are throttled to 5 per peer per minute.

### Running under systemd

`deploy/friday.service` is a **user** unit — the mic and speaker are reached
through this user's PipeWire session, and a system unit would need an explicit
seat handoff to touch audio at all.

    uv run friday install --now

The file in `deploy/` is a template: `friday install` renders `@ROOT@` to the
checkout path and does the daemon-reload and enable. Copying it by hand leaves
the placeholder in place and systemd tries to exec a literal `@ROOT@`.

Details worth knowing:

* `ExecStartPost` runs the smoke test, so systemd only calls the start
  successful once she actually answers. A process that booted but cannot serve
  `health` is not "running" in any sense the user cares about.
* `KillSignal=SIGINT`, because the app's handler unwinds the capture stream and
  releases the mic.
* `RequiresMountsFor` the NTFS volume: the project is not under `$HOME`, so
  without the mount the interpreter does not exist and systemd retries until
  the crash-loop brake trips.
* The app reads credentials from the 0600 `~/.friday/env` itself.
  `Environment=` lines are readable via `systemctl show`.

## The `friday` command

    friday start | stop | restart | status | logs
    friday ask "what branch am i on"      # one turn, no microphone
    friday say "the build is green"
    friday doctor                          # check what actually breaks
    friday install [--now] | uninstall     # systemd user unit
    friday token [--rotate]

Installed as a console entry point (`[project.scripts]`), so it works from
anywhere once the venv is on `PATH`.

### Two design decisions worth knowing

**It detects who owns the lifecycle.** The systemd unit sets `Restart=always`.
If `friday stop` signalled the process directly while systemd owned it, systemd
would resurrect it in three seconds and the command would look broken. So every
lifecycle operation asks first, and delegates to `systemctl --user` when the
unit is installed — even if it is currently stopped, because an installed unit
means the user's intent is systemd, and starting a competing bare process would
give them two daemons fighting over one microphone with only one visible to
`systemctl status`.

**"Running" means answering, not existing.** Liveness is the gateway answering
`health`; the PID is only a fallback for when the gateway is disabled. The
interesting failure — wedged, holding the mic, answering nothing — looks
perfectly alive to a PID check. `status` reports `running` and `healthy`
separately for that reason, and `start` distinguishes "failed to start" (exit 1)
from "started but not healthy" (exit 3), because the remedy differs: one wants a
retry, the other wants the log.

Exit codes are scriptable: `0` fine, `1` failed, `2` not running, `3` up but
unhealthy.

### PID recycling

Every PID read is verified against `/proc/<pid>/cmdline` before anything is
signalled. A pidfile surviving a reboot can name an unrelated process, and
`kill` does not ask whether you meant it.

### Shutdown is the dangerous part

`stop` sends **SIGINT first, always** — the app's handler unwinds the capture
stream and releases the microphone. Escalation is SIGINT → SIGTERM → SIGKILL.

Related hardening: the gateway's shutdown wait is now **bounded at 2s**.
`wait_closed()` waits for in-flight connection handlers, which made shutdown
depend on a remote peer's cooperation — a client that died mid-close-handshake
could hold it open indefinitely, delaying the mic release behind it. Shutdown
must never be blockable from the network.

### `friday doctor`

Every check corresponds to a failure this project has really had, ordered by
dependency so the first ✗ is the one to fix: credentials present and 0600, the
default source being a real input rather than a monitor, the source unmuted,
token file permissions, daemon and gateway health, voice loop up, and which
supervisor is in charge.
