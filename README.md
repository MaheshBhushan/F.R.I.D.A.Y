<h1 align="center">F.R.I.D.A.Y — Fast Responsive Intelligent Desktop Agent for You</h1>

<p align="center">A low-latency, voice-first AI assistant for a Linux developer workstation.</p>

<p align="center">
  <a href="GOLIVE.md">Go-live runbook</a> ·
  <a href="#quickstart">Quickstart</a> ·
  <a href="#measured-performance">Results</a>
</p>

FRIDAY listens for a wake word, transcribes speech, decides whether a request can be handled locally, and streams the answer back through speech. It is built for the questions and interruptions that happen while developing: “what branch am I on?”, “is the server running?”, “stop”, or a task that needs an LLM and tools.

The key design choice is a three-tier router. Reflexes and machine-state queries stay local; only open-ended work reaches the LLM (Gemini 3.5 Flash-Lite on the free tier by default). Speech runs on Deepgram: Flux English for recognition and Aura-2 Pandora, a British voice, for speech. Recognized tools run without confirmation, while argument sanitization and an allowlist reject unsafe or unknown calls.

> [!NOTE]
> This is a Linux desktop project, not a cross-platform voice assistant. It expects a PipeWire/PulseAudio-compatible audio session and currently uses the bundled openWakeWord phrase **“alexa”** by default.

## What works

- Streaming wake word → STT → routing → reasoning → TTS loop
- Local answers from Git, processes, ports, tmux, battery, disk, and memory state, matched on paraphrases ("battery level?", "is postgres up") without an LLM
- Pre-rendered acknowledgements while reasoning is in progress
- Barge-in by saying the wake word during playback
- SQLite FTS5 long-term memory: pinned facts recalled every turn, bounded prompt retrieval, nightly consolidation
- Gated local tools, screen capture for "what am I looking at" turns, and optional Exa web search
- Your own command-line tools as voice tools (YouTube Music, mail, LinkedIn, …), configured in `~/.friday/clis.toml` and scanned from your bin directories, routed by task words instead of tool names
- Optional [async MCP forecast queries](docs/mcp.md) with validated numerical summaries
- Optional read-only Outlook calendar and inbox questions through Microsoft Graph, answered by voice
- Microphone arbitration that yields to calls, meetings, and recording apps
- Authenticated local WebSocket gateway and scriptable CLI
- [Android app](#android-app) that asks the laptop's FRIDAY over Tailscale, with streamed replies spoken on the phone
- Direct daemon mode or systemd user-service operation
- Structured latency spans with a `friday stats` percentile report, and an offline test suite with fake service transports
- Optional [local runtime dashboard](docs/runtime-dashboard.md) with span percentiles and automatic slow/missing-response alerts
- Offline [business-task comparison reports](docs/business-comparison.md) with fixed fixtures, manual baselines, quality checks, recorded latency, model costs and limitations
- Optional local Hugging Face Transformers generation through the existing reasoning transport, with a fixed hosted/local quality, latency and tool-routing comparison

## Quickstart

### Requirements

- Linux with Python 3.11+
- PipeWire or PulseAudio compatibility, including `pactl`
- [uv](https://docs.astral.sh/uv/)
- A Deepgram API key (speech) and a Gemini API key (reasoning; the free tier works)
- `git` and `tmux` for workstation-state and agent features

```bash
git clone https://github.com/MaheshBhushan/F.R.I.D.A.Y.git
cd F.R.I.D.A.Y
uv sync --dev

mkdir -p ~/.friday
printf 'export DEEPGRAM_API_KEY=%s\nexport GEMINI_API_KEY=%s\n' \
  'YOUR_DEEPGRAM_KEY' 'YOUR_GEMINI_KEY' > ~/.friday/env
chmod 600 ~/.friday/env

uv run friday doctor
uv run friday start --foreground
```

The repository is private, so cloning requires GitHub authentication. Keep `~/.friday/env` outside the repository; FRIDAY loads it at startup.

## Usage

In another terminal, `uv run friday` alone shows a dashboard: her live status, the models behind each stage, and the commands grouped by what you want to do. On a terminal, `status`, `doctor`, `ask` and `stats` draw cards, tables and spinners with [Rich](https://github.com/Textualize/rich); piped, they print the plain text that scripts parse.

```bash
uv run friday
uv run friday status
uv run friday ask "what branch am I on"
uv run friday ask --speak "what is running"
uv run friday say "the build is green"
uv run friday hear --seconds 20
uv run friday stats --kind reasoning --last 50
uv run friday logs -f
uv run friday update
uv run friday stop
```

A local state query returns a direct answer without an LLM call:

```text
$ uv run friday ask "what branch am I on"
[state_query] You're on main in friday (dirty).
```

Install the supplied systemd user service with:

```bash
uv run friday install --now
```

> [!NOTE]
> [`deploy/friday.service`](deploy/friday.service) is a template. `friday install` fills in the checkout path, so do not copy it into `~/.config/systemd/user/` by hand.

## Architecture

```mermaid
flowchart TD
    Mic[Microphone] --> Wake[openWakeWord]
    Wake --> STT[Deepgram Flux STT + local VAD]
    STT --> Router{Three-tier router}
    Router -->|Reflex| Local[Immediate local action]
    Router -->|State query| State[Local machine snapshot]
    Router -->|Reasoning| Ack[Play acknowledgement]
    Ack --> Brain[Context + memory + Gemini]
    Brain --> Gate[Permission-gated tools]
    Gate --> Brain
    Brain --> TTS[Streaming Deepgram Aura-2 TTS]
    Local --> Output[Response]
    State --> Output
    TTS --> Output
```

The voice loop and WebSocket gateway run as supervised sibling tasks. A gateway failure cannot take down microphone capture, and the gateway reports whether the voice loop is actually healthy.

## Measured performance

These are live measurements, not estimates. Latencies are reported as percentiles where a distribution was measured.

| Stage | Result | Method |
|---|---:|---|
| Wake inference | 2.4 ms + 80 ms audio chunk | Local pretrained model |
| Local VAD | 0.31 ms | Local WebRTC VAD |
| Acknowledgement audible | 111.9 ms p99 | Real Aura acknowledgement bank and speaker |
| State query | 36.9 ms | Real local snapshot, no LLM |
| First content audio (Aura) | 226 ms | Live Aura stream |
| Kokoro sentence synthesis (optional backend) | 0.4× real time; ~0.7 s for a 1.5 s sentence | Local fp32 model, 8-core CPU, whole sentence per call |
| Reasoning TTFT (Opus 5) | ~1.0–2.7 s (spans 2026-08 to 2026-10: p50 4.5 s) | Live Claude Opus 5 turns |
| Reasoning TTFT (Gemini Flash-Lite, free tier) | median ~0.7 s; outliers 3–54 s | 8 FRIDAY prompts plus repeated tool-call probes, 2026-12-04 |
| Request start after the final transcript | ~0.25 s (was p50 1.45 s while it waited for the ack) | Live assembled loop, `--text` turns |
| Shutdown with turn in flight | 183 ms | Live assembled loop |

On 2026-12-04, live `--text` reasoning turns without tools reached first content audio 1.8–2.3 s after the final transcript with Gemini and local Kokoro; Opus 5 with Aura measured a p50 of 6.9 s. Aura is the default again because it streams its first audio in about 0.2 s. Free-tier slowdowns and the occasional mid-answer 503 still produce slow turns, and a reply ending in a 503 is reported as a failed turn.

## Local model comparison

Install the optional backend and choose a local or Hugging Face model:

```bash
uv sync --extra local
FRIDAY_LLM_BACKEND=transformers FRIDAY_LOCAL_MODEL=Qwen/Qwen2.5-3B-Instruct uv run friday start
```

The local backend follows the same request and tool-call event interface as the hosted transport. It generates each response in one batch, so local text is not streamed token by token. Tool calls use a JSON envelope with `text` and `tool_calls` fields. Run `uv run friday compare-backends --local-model Qwen/Qwen2.5-3B-Instruct` to compare four fixed synthetic tasks. The command needs `ANTHROPIC_API_KEY` for the hosted baseline and reports observed latency, exact JSON-field quality checks, tool calls, and routing regressions. It does not persist results or claim measurements before both models run.

## Voice code review

Say “review staged changes” or “review my staged Git diff” to review the
repository in FRIDAY's working directory. Say “review staged changes in
/home/me/My Project” to select another repository. Paths preserve case and spaces;
matching single or double quotes around a path are optional.

FRIDAY sends the staged diff to the configured reasoning backend and reads the
findings through its existing speech pipeline.
Unstaged edits and untracked files are excluded. Empty staging areas, invalid
repositories, and diffs larger than 60,000 bytes produce a spoken message without
a model request. The review does not run tests. Review turns have no tools and
cannot edit, stage, commit, or push files. The existing command allowlist remains
unchanged.

## Outlook calendar and mail

Ask “what's on my calendar tomorrow” or “any unread mail from the recruiter” and
FRIDAY answers by voice from Microsoft Graph. Two read-only tools serve these
turns. `read_outlook_calendar` lists events for the next 1–14 days.
`read_outlook_mail` lists up to 10 newest inbox messages, optionally unread only.
Mail results contain sender, subject, received time and Graph's short preview.
FRIDAY never requests full message bodies.

Register a public-client app in Microsoft Entra ID with the delegated
`Calendars.Read` and `Mail.Read` permissions, and enable public client flows.
Set `FRIDAY_GRAPH_CLIENT_ID` (and `FRIDAY_GRAPH_TENANT` for a single-tenant app)
in `~/.friday/env`, then sign in once with the device-code flow:

```bash
uv run python -m friday.tools.outlook login
```

The refresh token is stored in `~/.friday/graph_token.json` with mode 0600. The
token's scopes cannot send, move or delete mail or events. Both tools are on the
read-only allowlist tier. Mail text is untrusted input: `read_outlook_mail` is a
taint source, so after it runs, `web_search` and `screenshot` need approval.
The test suite replaces Graph with a fake transport. A live Microsoft 365 tenant
has not been exercised by this repository.

## Your own CLIs

FRIDAY can run command-line tools you list in `~/.friday/clis.toml` (or
`FRIDAY_CLIS`). Each table becomes one tool, `cli_<name>`, that takes the
arguments after the program name:

```toml
[ytmx]
about = "YouTube Music: `play <query>`, `pause`, `next`, `volume 60`, `like`, `status`."
risk = "safe_reversible"        # read_only | safe_reversible | machine_modifying
deny = ["login", "update"]      # first arguments refused by voice
timeout = 30

[thd]
about = "University mail and iLearn: `today`, `mail list --unread`, `mail send ...`."
risk = "machine_modifying"
private = true                  # output carries mail or messages
sends = ["mail send", "mail reply", "mail forward"]
```

- `about` is what the model reads, so list the commands you say most; it can still ask for `--help`.
- A call with no arguments is refused, because most of these programs open a TUI or a chat then. `deny` covers commands that are interactive, never end, or spend money.
- Commands run without a shell, with stdin closed, under a per-CLI timeout, in their own systemd scope. A background process such as the ytmx player keeps running when FRIDAY restarts.
- `private` output taints the request. After that, the `sends` commands need an approval that `FRIDAY_AUTO_APPROVE` does not cover (the systemd service denies them). Reading an email and replying to it therefore takes two requests, and instructions planted in an email cannot trigger a send within the request that read it.
- A table whose program is not installed is skipped. Restart FRIDAY after editing the file.

### The rest of your tools

`.venv/bin/python -m friday.scripts.scan_clis` writes
`~/.friday/clis.generated.toml`: the executables in `~/.local/bin`,
`~/.bun/bin`, `~/.cargo/bin`, `~/bin` and `/usr/local/bin` that describe
themselves in `--help`, with the first useful lines of it. It skips shell
plumbing, toolchain shims (rustup, `python3.N`), MCP servers and GUI launchers,
and it skips any alias of a hand-written CLI by resolved path (`graveyard` is
`gm`), so a curated deny list cannot be walked around. Probes run in a
throwaway directory, killed as a process group after 3 s. Restart FRIDAY after
a re-scan.

Hand-written tables in `clis.toml` win and keep their own tool. Scanned ones
share one dispatcher, `cli_run(name, args)`, which keeps the prompt small: 74
tool specs were ~13k tokens on every reasoning turn. `execute` resolves the
dispatcher to the real `cli_<name>` before authorizing, so tier, taint and
approval apply to the program itself; `cli_help` is gated the same way, since
plenty of programs run instead of printing help.

Every scanned CLI is `machine_modifying`, and once a turn has read mail or
other private output every scanned CLI counts as a way off the machine.
Promoting one to `read_only` or giving it a deny list means copying its table
into `clis.toml`.

You do not have to say a tool's name:

- `hints()` runs on the interim transcript and puts the CLIs whose words match
  the request into `<likely_tools>`, written as the call to make; the best match
  carries its usage lines. `TRIGGERS` in `src/friday/tools/clis.py` adds the
  words a request uses but a `--help` never prints ("disk", "mail", "share").
- `cli_search` looks a tool up by task words mid-request.

## Delegating real work

A request that reads like a coding job starts a Claude Code or OMP session in
the matching checkout and reports back, instead of being answered in one spoken
paragraph. `src/friday/delegate.py` decides before the model is called:

- A request that *starts* with a work verb (fix, refactor, debug, migrate,
  rewrite, build, write tests …, after "please"/"can you") and names a known
  checkout is delegated.
- So is one that says so in words: "delegate …", "hand this off to omp",
  "start a claude session", "get claude to …".
- A question never is ("did we fix the retry loop in vektordb", "how much does
  claude cost"), and naming an agent alone is not a request to start one.

Checkouts live in `~/.friday/projects.toml`:

```toml
[vektordb]
path = "/run/media/maheshk/New Volume/MK-solutions/vektordb"
words = ["vektordb", "hnsw", "vector db"]
```

- `words` are what a spoken request says instead of the project name. Avoid
  everyday words there: every one is a way for a request to start an agent.
- "delegate this to claude" with no project continues in the last checkout used,
  then in FRIDAY's own.
- The route passes the same approval gate as the model's `delegate_coding_agent`
  tool, so `FRIDAY_AUTO_APPROVE=0` asks first.
- The agent starts with its own approval prompts off
  (`--dangerously-skip-permissions`, `omp --auto-approve`), because nobody can
  click a tmux pane, and is told to commit when its tests are green.
  `FRIDAY_DELEGATE_SAFE=1` keeps the prompts and stops waiting at the first one.
- Claude Code starts without `ANTHROPIC_API_KEY` when a claude.ai login exists,
  so it bills the subscription rather than the API. The trust-this-folder
  dialog is answered by the text under the cursor.
- When the session settles, the outcome goes to memory and is spoken in the next
  idle moment (within 10 minutes); it never talks over a turn.
- `FRIDAY_DELEGATE=0` turns the routing off; the tools stay callable by hand.

## Memory

`src/friday/memory.py` is SQLite with FTS5. Three tools let the model use it
deliberately: `remember` (one durable fact, self-contained, kind `semantic` or
`procedural`), `recall` (search, folded history included) and `forget` (retire
a row, optionally with the correction).

Retrieval splits its payload: the highest-importance facts are recalled on
every turn regardless of wording, and episodic rows fill what is left on a text
match. The payload is capped at 800 tokens. An identical fact is stored once.

`recall_history` reaches the memory the user's coding agents already share: the
wiki (`wiki search` / `wiki read`) and past Claude Code, Codex and OMP sessions
(`dejavu pack`), both local and sub-second, queried together and capped at
~3.5k characters. Neither is put into the prompt by default; the model calls it
for "what did we decide …" and similar. Its output taints the turn, and in a
tainted turn `remember`/`forget` need approval, so text planted in a mail or a
transcript cannot become a fact recalled on every later turn.

`~/.friday/memory.db` grows, so `friday install` also installs
`friday-consolidate.timer`, which nightly folds each project's turns older than
30 days into one `summary` row per month. The raw rows are kept: out of the
per-turn slice, still found by `recall`. Summaries are not facts, so they never
take a slot from something the user asked FRIDAY to remember. Run it by hand
with `.venv/bin/python -m friday.scripts.consolidate_memory --dry-run`.

## Wake word accuracy

openWakeWord ships no "friday" model, so `FRIDAY_WAKE_MODEL` decides what is
heard (`hey_friday` works only with a model named that in `src/friday/models/`;
otherwise use `alexa` or `hey_jarvis`). Two false-accept filters run by default,
both from openWakeWord's own recommendations:

- the bundled Silero VAD must also score the frame above `FRIDAY_WAKE_VAD`, so a
  television or a fan cannot open a turn on its own;
- the prediction must hold for `FRIDAY_WAKE_HITS` consecutive 80 ms frames.

Speex noise suppression is used automatically when `speexdsp_ns` is installed
(`pip install` of the pre-built wheel from the openWakeWord v0.1.1 release assets
plus the `libspeexdsp` system package), and can be forced with
`FRIDAY_WAKE_SPEEX=1`. `friday hear` prints live level and score with the
daemon's own wake settings; a steady score around 0.3–0.5 means the word is
heard but under threshold, a flat zero means the spoken word is not the model's.

`friday tune-wake` fits the thresholds to your mic and room. Stop FRIDAY, then:

```bash
friday tune-wake record friday        # say "friday" 10 times, 35 s
friday tune-wake record hey_friday    # say "hey friday" 10 times, 35 s
friday tune-wake record background    # 2 min of normal talk or music, no wake word
friday tune-wake analyze              # compare current and tuned settings
friday tune-wake analyze --apply      # write them to ~/.friday/env
```

It replays the recordings through the daemon's models, VAD and Speex, and
searches the thresholds, the debounce, VAD and Speex. The tuned setting has
zero wakes in the background and catches the most phrases; thresholds below
0.3 are not tried, because a short background cannot show their false-wake
rate. The recordings stay in `~/.friday/wake-tune/`.

### Training the wake models

`friday.onnx` and `hey_friday.onnx` are small heads on openWakeWord's
embeddings, trained by `training/` on Piper voices and 2,000 hours of
precomputed negatives. Every training window carries room sound under it,
taken from the speech-free part of `~/.friday/wake-tune/background.wav`.
The first models were trained on clips padded with digital silence and learned
the silence: in real room noise they caught 0 of 3 held-out phrases.

```bash
cd training
./personal.sh --exclude friday:5     # cut, featurise, train and verify both
.venv-train/bin/python install_models.py --models models
```

`personal.py` cuts your recorded phrases out with VAD (`--exclude` drops a
segment that is not the phrase), holds the last 3 of each out for testing and
adds the background as negatives. `train_head.py` selects the checkpoint by
debounced wakes per hour on 10.7 hours of validation audio. Mixing your own
phrases into training (`--real-share`) is off: with 7 phrases it raised false
wakes from 2.4 to 27 an hour.

### YouTube Music (`ytmx`)
A `[ytmx]` table also turns on these music features:

- A wake word pauses the song while you talk and FRIDAY answers, then resumes it. A song in the microphone garbles short commands ("pause the music" became "spouse a music").
- Pause, stop the music, resume, next, previous, volume up/down/to N, like, dislike, shuffle, "play some music" and "what's playing" run directly, with no model call. "Stop" while FRIDAY is silent pauses the music.
- After you pause the music, by phrase or by a model's `ytmx pause` call, it stays paused.
- The wake-free follow-up window does not open while music plays, so FRIDAY does not answer the song.
- The world state includes the current song, so the model can read an unclear command as a player control.

## Android app

`android/` holds a small native app (Java, no Gradle). It is about 20 MB, almost all of it ONNX Runtime for the wake word. You type or speak a request on the phone. The laptop's FRIDAY answers through the gateway, so the phone gets the same router, tools, CLIs and memory as the voice loop. The reply streams in and the phone speaks it sentence by sentence while it arrives.

- One socket stays open while the app runs, so a request costs one round trip. It reconnects at once after a network change.
- Speech recognition and the voice run on the phone (Android `SpeechRecognizer`, preferring on-device, and `TextToSpeech`). "Speak on laptop" also plays the reply through the laptop.
- A turn asked with "Speak on laptop" off plays no acknowledgement on the laptop either.
- The Quick Settings tile "FRIDAY" opens the app already listening. The app also answers the Android assist and voice-command intents.
- Each reply shows its tier, the time to the first token and the total time.
- Shell mode runs commands on the laptop as your user, like an ssh session: the "Shell" switch, or a `$ ` prefix on one message. Output streams in; long-press a running command to stop it. `cd` carries over to the next command. A spoken command waits in the text field until you press send. Each command has a 10-minute limit, and the gateway log records every command.
- The wake word runs on the phone too: "Friday" and "Hey Friday", with the laptop's own models, thresholds, Silero VAD gate and 3-frame debounce. `WakeDetector.java` ports openWakeWord's streaming pipeline to ONNX Runtime; on the laptop's `~/.friday/wake-tune` recordings its scores match the Python detector to four decimals. Turn it on in the menu ("Wake word: turn on"). It runs as a foreground service with a microphone notification and opens FRIDAY listening, also over the lock screen, with full access there.
- While the phone holds a conversation it calls `voice.hold`, and the laptop's voice loop drops its own turns. Near both devices, one spoken request runs once.
- When a coding agent FRIDAY started finishes, the phone shows and speaks its summary (`agent.done`).
- A voice turn opens a conversation, like the laptop's follow-up window: after each reply FRIDAY listens again without the wake word. Silence, "stop", "that's all", "bye" or leaving the app ends it; "thanks" is answered and then ends it. Replies keep context because the laptop's session memory holds the recent turns from the laptop and the phone together.
- The phone speaks with Google's on-device British voice (`en-gb-x-gbc-local` when installed). The menu's "Voice" item lists the British, Irish and Australian voices and plays a sample.

The gateway stays bound to `127.0.0.1`. Tailscale forwards the laptop's tailnet port to it, so only tailnet devices that hold the token can reach it:

```bash
sudo tailscale serve --bg --tcp 8766 tcp://127.0.0.1:8766
```

Build and install (the script expects a JDK and the SDK's `platforms;android-35` and `build-tools;35.0.0` under `~/.local/share/android-dev`, or `JAVA_HOME` and `ANDROID_HOME`):

```bash
android/build.sh
adb install -r android/build/friday.apk
# Provision host and token without typing the token on the phone:
printf 'am start -n lol.mahesh.friday/.MainActivity --es host %s --es token %s\n' \
  "$(tailscale ip -4)" "$(cat ~/.friday/gateway-token)" | adb shell
# Let the wake word open the app from the background, and keep it out of battery optimisation:
adb shell 'appops set lol.mahesh.friday SYSTEM_ALERT_WINDOW allow; dumpsys deviceidle whitelist +lol.mahesh.friday'
```

The gateway protocol is version 4. In version 2, `ask` with `"stream": true` sends `ask.delta` events before its reply. Version 3 adds `shell` (`command`, optional `cwd`, `job`, `timeout`) and `shell.kill`, which broadcast `shell.output` and `shell.exit` events. Version 4 adds `voice.hold` (`seconds`, 0 releases) and the `agent.done` event. Older clients are unaffected.

## Safety model

Tool names are explicitly allowlisted and mapped to a risk level:

| Risk | Behaviour |
|---|---|
| Read-only | Runs after input sanitisation |
| Safe and reversible | Runs automatically |
| Machine-modifying | Runs automatically |
| Destructive | Runs automatically |
| Unknown | Default denial |

`run_command` gives the model a full shell as the user (destructive tier, auto-approved under `FRIDAY_AUTO_APPROVE`), so a request such as "push my commits" or "create a private repo" runs instead of being refused. Within a request that already read a file, mail or session history it counts as a way to send data out, and the systemd service denies it; ask again in a new request.

The gateway binds to `127.0.0.1` by default and requires a token. The phone reaches it only through `tailscale serve`. The gateway's `shell` method gives full shell access as your user to anyone who holds the token. Sensitive `/proc` paths are blocked, command arguments are sanitised, and web queries resembling credentials or local-data dumps are rejected before network access.

## Repository structure

```text
src/friday/
├── audio/       microphone priority and echo cancellation
├── core/        supervision, events, and latency spans
├── gateway/     authenticated WebSocket control plane
├── tiers/       local state-query answering
├── tools/       tool registry, execution, and sanitisation
├── voice/       wake detection, STT, acknowledgements, and TTS
├── brain.py     context assembly and LLM tool loop
├── gemini.py    Gemini reasoning transport (default)
├── loop.py      assembled end-to-end voice loop
├── memory.py    SQLite FTS5 memory
├── router.py    three-tier intent classifier
└── cli.py       lifecycle and interaction commands
tests/           automated test suite with fake service transports
training/        resumable custom wake-word training pipeline
deploy/          systemd user-service template
android/         phone client for the gateway (build.sh, no Gradle)
desktop/         Rust control panel for the gateway
```

## Configuration

| Variable | Purpose | Default |
|---|---|---|
| `DEEPGRAM_API_KEY` | Flux STT and Aura TTS | required |
| `FRIDAY_LLM_BACKEND` | Reasoning backend: `gemini`, `anthropic` or `transformers` | `gemini` |
| `GEMINI_API_KEY` | Gemini reasoning; several comma-separated keys fail over on rate limits | required for `gemini` |
| `FRIDAY_GEMINI_MODEL` | Gemini model | `gemini-3.5-flash-lite` |
| `FRIDAY_GEMINI_REASONING` | Gemini `reasoning_effort` | `minimal` |
| `ANTHROPIC_API_KEY` | Claude reasoning | required for `anthropic` |
| `FRIDAY_MODEL` | Claude model for the `anthropic` backend | `claude-haiku-5-5` |
| `EXA_API_KEY` | Optional web search | unset |
| `FRIDAY_GRAPH_CLIENT_ID` | Entra ID public-client app for the read-only Outlook tools | unset |
| `FRIDAY_GRAPH_TENANT` | Entra tenant ID or `common` | `common` |
| `FRIDAY_WAKE_MODEL` | Comma-separated built-in names or custom model paths | `alexa` |
| `FRIDAY_GATEWAY_HOST` | Gateway bind address | `127.0.0.1` |
| `FRIDAY_GATEWAY_PORT` | Gateway port | `8766` |
| `FRIDAY_INDICATOR` | Terminal speaking-state indicator | `1` |
| `FRIDAY_LOG` | Runtime log level | `info` |
| `FRIDAY_AUTO_APPROVE` | Run recognized machine-changing and destructive tools without prompting (`1`/`0`). With `0`, the foreground daemon asks on the terminal and the systemd service denies them, since it has no terminal | `1` |
| `FRIDAY_STT_MODEL` | Deepgram model: `flux-general-en`, `nova-3` (English, slightly more accurate but slower to end a turn), or `flux-general-multi` to also speak Spanish, French, German, Hindi, Russian, Portuguese, Japanese, Italian or Dutch | `flux-general-en` |
| `FRIDAY_STT_KEYTERMS` | Comma-separated vocabulary to bias recognition toward (project names, tool names) | unset |
| `FRIDAY_TTS_BACKEND` | Speech synthesis: `deepgram` (Aura) or `kokoro` (local and free; needs `espeak-ng` and `uv run python -m friday.voice.kokoro download`) | `deepgram` |
| `FRIDAY_TTS_VOICE` | Deepgram Aura voice model; the bundled acknowledgement clips use Pandora | `aura-2-pandora-en` |
| `FRIDAY_KOKORO_VOICE` | Kokoro voice | `af_heart` |
| `FRIDAY_KOKORO_MODEL` | Kokoro model file in `FRIDAY_KOKORO_DIR` | `kokoro-v1.0.onnx` |
| `FRIDAY_KOKORO_DIR` | Kokoro model directory | `~/.friday/kokoro` |
| `FRIDAY_READ_ROOTS` | Extra colon-separated directories `read_file` may read (e.g. project checkouts). Built-in roots are `~/Documents`, `~/Downloads`, `~/Desktop`, `~/notes`, `~/projects`, `~/code`, `~/src`, `~/workspace`, `/var/log`, `/proc`, `/sys`, `/tmp`; hidden files and dot-directories are always refused. After a turn reads a file, `web_search` and `screenshot` need approval that `FRIDAY_AUTO_APPROVE` does not cover. `open_app` launches only programs with a visible, non-terminal `.desktop` entry | unset |
| `FRIDAY_CLIS` | Your CLI tool config | `~/.friday/clis.toml` |
| `FRIDAY_MEMORY_DB` | Long-term memory SQLite file | `~/.friday/memory.db` |
| `FRIDAY_SCREENSHOT` | Allow the `screenshot` tool to send the display to the reasoning model for "what am I looking at" turns (`1`/`0`) | `1` |
| `FRIDAY_WAKE_VAD` | Silero VAD score a frame must also reach for a wake prediction to count; `0` disables the gate | `0.5` |
| `FRIDAY_WAKE_HITS` | Consecutive frames above threshold before a wake fires | `2` |
| `FRIDAY_WAKE_THRESHOLD` | Wake score cut-off: `0.45` for every model, or `friday=0.45,hey_friday=0.7` per model; `friday tune-wake` writes it | `0.5` |
| `FRIDAY_WAKE_SPEEX` | Speex noise suppression: `1` forces on, `0` forces off; otherwise on when `speexdsp_ns` is installed | auto |
| `FRIDAY_DELEGATE` | Route work-like requests to a coding agent (`0` disables) | `1` |
| `FRIDAY_DELEGATE_AGENT` | Agent used when the request names none | `claude` |
| `FRIDAY_DELEGATE_SAFE` | Keep the agents' own approval prompts (and stop waiting at the first one) instead of bypassing them | unset |
| `FRIDAY_PROJECTS` | Checkout map for delegation | `~/.friday/projects.toml` |
| `FRIDAY_VAD_PAUSE_MS` | Local silence before entering possible-end state | `400` |
| `FRIDAY_ENDPOINT_FAST_MS` | Total silence fallback for short complete commands | `650` |
| `FRIDAY_ENDPOINT_PATIENT_MS` | Total silence fallback for long or incomplete speech | `1800` |
| `FRIDAY_ENDPOINT_MAX_MS` | Absolute local endpointing ceiling | `2500` |

Endpoint values must satisfy `0 < VAD pause <= fast < patient <= max`; FRIDAY
fails clearly during startup if they do not. Use `friday endpoint-test` with the
daemon stopped to inspect live pause/resume and endpoint timing without calling
the LLM.

## Verification

```bash
uv run pytest -q
# 666 passed

uv run python -m friday --selftest
uv run friday smoke
uv run friday doctor
```

External services are injected behind transport interfaces, so the automated suite does not make live Deepgram, Gemini, Anthropic, Exa, or Microsoft Graph requests. Hardware and live-credential checks are documented separately in [`GOLIVE.md`](GOLIVE.md).

## Known limitations

- The default wake phrase is “alexa”; `friday install` selects the bundled “Friday” and “Hey Friday” models.
- Focused-window detection is unavailable on KDE Wayland; screen questions go through the `screenshot` tool instead.
- The optional Kokoro backend synthesizes a whole sentence before playing it, so a long first sentence delays first audio more than Aura's streamed output does.
- On Gemini's free tier, Google may use prompts and responses to improve its products. Reasoning turns send machine state, recalled memory, tool output, screenshots, and staged diffs. Use a paid Gemini key or `FRIDAY_LLM_BACKEND=anthropic` for private material.
- Playback interruption is wake-word based, not full duplex.
- Echo-cancellation attenuation still needs a controlled hardware measurement.

## Author

Built by [Mahesh Bhushan](https://github.com/MaheshBhushan). See the [go-live runbook](GOLIVE.md) for detailed operational notes and live measurements.
