# FRIDAY desktop

A native control panel for FRIDAY, written in Rust with [GPUI](https://www.gpui.rs/) through `gpui-kit`.

It connects to the daemon's WebSocket gateway and shows:

- the live indicator state (idle, listening, thinking, talking, suspended), pushed by `state.changed` events
- voice-loop health, microphone state, uptime, turn and client counts
- the apps that currently outrank FRIDAY for the microphone
- recent turns, spoken or typed, with their routing tier and any error

From the composer, **Enter** runs a turn with `ask`, and **Ctrl+Enter** speaks the text with `say`. The **Speak reply** switch makes FRIDAY answer an `ask` out loud.

## Run

FRIDAY must be running, because the panel only talks to its gateway:

```bash
uv run friday start --detach
cd desktop
cargo run --release
```

The first build compiles GPUI and takes several minutes.

## Configuration

The panel reads the same settings as the `friday` CLI:

| Variable | Default |
|---|---|
| `FRIDAY_GATEWAY_URL` | built from the host and port below |
| `FRIDAY_GATEWAY_HOST` | `127.0.0.1` |
| `FRIDAY_GATEWAY_PORT` | `8766` |
| `FRIDAY_GATEWAY_TOKEN` | read from the token file |
| `FRIDAY_GATEWAY_TOKEN_FILE` | `$FRIDAY_HOME/gateway-token` |
| `FRIDAY_HOME` | `~/.friday` |

The panel never creates a token. The daemon creates one on its first start.

## Design

- `protocol.rs` holds the gateway wire format and typed results.
- `gateway.rs` runs a monitor thread. It keeps one connection open to poll `health`, `state`, `spans.recent` and `mic.owners`, receives events, and reconnects with backoff. Each `ask` and `say` uses its own short-lived connection, because the gateway answers one request at a time per connection and a slow reasoning turn would otherwise stall the status polling.
- `model.rs` holds the view state without GPUI. It keeps a typed question visible until the daemon's own turn list contains it.
- `app.rs` is the window.

Run `cargo test` for the protocol, gateway decoding, and model tests.
