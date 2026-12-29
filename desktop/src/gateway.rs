//! Talking to the FRIDAY gateway from background threads.
//!
//! The gateway dispatches one request at a time per connection, so a slow
//! `ask` would stall every health poll queued behind it. Two kinds of
//! connection keep those apart:
//!
//! * `spawn_monitor` holds one long-lived connection that polls status and
//!   receives `state.changed` events, reconnecting when the daemon restarts.
//! * `call` opens a short-lived connection per `ask` / `say`, the way the
//!   `friday` CLI does.

use std::collections::HashMap;
use std::io::ErrorKind;
use std::net::{TcpStream, ToSocketAddrs};
use std::path::PathBuf;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::{self, Receiver, Sender};
use std::thread;
use std::time::{Duration, Instant};

use serde::de::DeserializeOwned;
use serde_json::{Value, json};
use tungstenite::{Message, WebSocket};

use crate::protocol::{self, Frame, Health, MicState, Owner, RecentTurns};

const LOOPBACK: &str = "127.0.0.1";
const DEFAULT_PORT: &str = "8766";
const CONNECT_TIMEOUT: Duration = Duration::from_secs(3);
const HANDSHAKE_TIMEOUT: Duration = Duration::from_secs(5);
/// Short, so the monitor loop can interleave reads with its poll schedule.
const READ_SLICE: Duration = Duration::from_millis(100);
const POLL_EVERY: Duration = Duration::from_secs(2);
/// `mic.owners` makes the daemon shell out to pactl, so it is polled rarely.
const OWNERS_EVERY: Duration = Duration::from_secs(10);
const RECENT_TURNS: u32 = 50;
const RETRY_MIN: Duration = Duration::from_secs(1);
const RETRY_MAX: Duration = Duration::from_secs(10);
/// A reasoning turn with several tool rounds can take a while.
pub const ASK_TIMEOUT: Duration = Duration::from_secs(180);
pub const SAY_TIMEOUT: Duration = Duration::from_secs(60);
/// How long dropping the monitor waits for it to close its connection.
const SHUTDOWN_WAIT: Duration = Duration::from_millis(250);

#[derive(Clone, Debug)]
pub struct Config {
    pub url: String,
    pub token: Option<String>,
}

impl Config {
    /// Same sources, same precedence as `friday.gateway.auth`: the
    /// `FRIDAY_GATEWAY_TOKEN` variable, then the token file. This never
    /// mints a token; the daemon does that on its first start.
    pub fn from_env() -> Self {
        let var = |name: &str| std::env::var(name).ok().filter(|v| !v.is_empty());
        let url = var("FRIDAY_GATEWAY_URL")
            .unwrap_or_else(|| default_url(var("FRIDAY_GATEWAY_HOST"), var("FRIDAY_GATEWAY_PORT")));
        let token = std::env::var("FRIDAY_GATEWAY_TOKEN")
            .ok()
            .filter(|t| !t.trim().is_empty())
            .or_else(|| {
                let text = std::fs::read_to_string(token_path()).ok()?;
                let token = text.trim().to_string();
                (!token.is_empty()).then_some(token)
            });
        Self { url, token }
    }
}

/// Mirrors `friday.gateway.client`: a bind-all host is dialled on loopback.
fn default_url(host: Option<String>, port: Option<String>) -> String {
    let host = match host.as_deref() {
        None | Some("0.0.0.0" | "::") => LOOPBACK.to_string(),
        Some(v6) if v6.contains(':') => format!("[{v6}]"),
        Some(name) => name.to_string(),
    };
    format!("ws://{host}:{}", port.as_deref().unwrap_or(DEFAULT_PORT))
}

fn token_path() -> PathBuf {
    if let Ok(path) = std::env::var("FRIDAY_GATEWAY_TOKEN_FILE") {
        return PathBuf::from(path);
    }
    let home = std::env::var("FRIDAY_HOME")
        .map(PathBuf::from)
        .unwrap_or_else(|_| dirs::home_dir().unwrap_or_default().join(".friday"));
    home.join("gateway-token")
}

/// What the monitor thread reports to the window.
#[derive(Clone, Debug, PartialEq)]
pub enum Update {
    Connecting,
    Connected,
    Disconnected(String),
    State { state: String, detail: String },
    Health(Health),
    Mic(MicState),
    Owners(Vec<Owner>),
    Turns(RecentTurns),
}

type Socket = WebSocket<TcpStream>;

fn open(config: &Config) -> Result<Socket, String> {
    let token = config.token.as_deref().ok_or_else(|| {
        format!(
            "no gateway token at {} (start FRIDAY once, or set FRIDAY_GATEWAY_TOKEN)",
            token_path().display()
        )
    })?;
    let uri: tungstenite::http::Uri = config
        .url
        .parse()
        .map_err(|e| format!("bad gateway url {}: {e}", config.url))?;
    let host = uri
        .host()
        .ok_or_else(|| format!("no host in {}", config.url))?;
    let port = uri.port_u16().unwrap_or(80);
    let addr = (host, port)
        .to_socket_addrs()
        .map_err(|e| format!("cannot resolve {host}: {e}"))?
        .next()
        .ok_or_else(|| format!("cannot resolve {host}"))?;
    let stream = TcpStream::connect_timeout(&addr, CONNECT_TIMEOUT)
        .map_err(|e| format!("gateway not reachable at {}: {e}", config.url))?;
    stream
        .set_read_timeout(Some(HANDSHAKE_TIMEOUT))
        .map_err(|e| e.to_string())?;
    let (mut socket, _) = tungstenite::client(config.url.as_str(), stream)
        .map_err(|e| format!("websocket handshake failed: {e}"))?;

    send(&mut socket, &protocol::connect("connect", token))?;
    wait_for(
        &mut socket,
        "connect",
        Instant::now() + HANDSHAKE_TIMEOUT,
        |_| {},
    )?;
    Ok(socket)
}

fn send(socket: &mut Socket, frame: &str) -> Result<(), String> {
    socket
        .send(Message::text(frame))
        .map_err(|e| format!("send failed: {e}"))
}

/// Read one text frame. `Ok(None)` means the read slice elapsed quietly.
fn read_frame(socket: &mut Socket) -> Result<Option<Frame>, String> {
    match socket.read() {
        Ok(Message::Text(text)) => protocol::parse_frame(text.as_str()).map(Some),
        Ok(Message::Close(_)) => Err("gateway closed the connection".into()),
        Ok(_) => Ok(None),
        Err(tungstenite::Error::Io(e))
            if matches!(e.kind(), ErrorKind::WouldBlock | ErrorKind::TimedOut) =>
        {
            Ok(None)
        }
        Err(e) => Err(format!("connection lost: {e}")),
    }
}

/// Wait for the response to `id`, handing any events to `on_event`.
fn wait_for(
    socket: &mut Socket,
    id: &str,
    deadline: Instant,
    mut on_event: impl FnMut(Frame),
) -> Result<Value, String> {
    socket
        .get_ref()
        .set_read_timeout(Some(READ_SLICE))
        .map_err(|e| e.to_string())?;
    while Instant::now() < deadline {
        match read_frame(socket)? {
            Some(Frame::Response { id: got, result }) if got == id || got == "-" => {
                return result.map_err(|e| e.to_string());
            }
            Some(event @ Frame::Event { .. }) => on_event(event),
            Some(Frame::Response { .. }) | None => {}
        }
    }
    Err("timed out waiting for the gateway".into())
}

/// One request on its own connection. Blocking: run it off the UI thread.
pub fn call(
    config: &Config,
    method: &str,
    params: Value,
    timeout: Duration,
) -> Result<Value, String> {
    let mut socket = open(config)?;
    send(&mut socket, &protocol::request("1", method, params))?;
    let result = wait_for(&mut socket, "1", Instant::now() + timeout, |_| {});
    goodbye(&mut socket);
    result
}

/// Send a close frame, so the gateway sees a clean disconnect rather than a
/// dropped socket (which it logs as a failed connection handler).
fn goodbye(socket: &mut Socket) {
    let _ = socket.close(None);
    let _ = socket.flush();
}

pub fn call_as<T: DeserializeOwned>(
    config: &Config,
    method: &str,
    params: Value,
    timeout: Duration,
) -> Result<T, String> {
    let value = call(config, method, params, timeout)?;
    serde_json::from_value(value).map_err(|e| format!("unexpected {method} reply: {e}"))
}

/// The monitor thread's output, and the switch that stops it.
pub struct Monitor {
    pub updates: Receiver<Update>,
    stop: Arc<AtomicBool>,
    /// Disconnects when the thread exits.
    exited: Receiver<()>,
}

impl Monitor {
    /// Close the connection cleanly, waiting at most `wait` for the thread.
    pub fn shutdown(&self, wait: Duration) {
        self.stop.store(true, Ordering::SeqCst);
        let _ = self.exited.recv_timeout(wait);
    }
}

/// Dropping the monitor (the window closed) closes its connection, so the
/// process can exit right after without leaving a half-open socket behind.
impl Drop for Monitor {
    fn drop(&mut self) {
        self.shutdown(SHUTDOWN_WAIT);
    }
}

/// Start the monitor thread. It exits on `shutdown` or once `updates` is dropped.
pub fn spawn_monitor(config: Config) -> Monitor {
    let (tx, updates) = mpsc::channel();
    let (exited_tx, exited) = mpsc::channel::<()>();
    let stop = Arc::new(AtomicBool::new(false));
    let flag = stop.clone();
    thread::Builder::new()
        .name("friday-monitor".into())
        .spawn(move || {
            let _exited = exited_tx;
            let mut retry = RETRY_MIN;
            while !flag.load(Ordering::SeqCst) {
                if tx.send(Update::Connecting).is_err() {
                    return;
                }
                let started = Instant::now();
                let reason = match monitor(&config, &tx, &flag) {
                    Ok(()) => return,
                    Err(reason) => reason,
                };
                if tx.send(Update::Disconnected(reason)).is_err() {
                    return;
                }
                // A session that stayed up a while resets the backoff.
                if started.elapsed() > RETRY_MAX {
                    retry = RETRY_MIN;
                }
                let resume = Instant::now() + retry;
                while Instant::now() < resume && !flag.load(Ordering::SeqCst) {
                    thread::sleep(READ_SLICE);
                }
                retry = (retry * 2).min(RETRY_MAX);
            }
        })
        .expect("failed to start the gateway monitor thread");
    Monitor {
        updates,
        stop,
        exited,
    }
}

/// One monitor session. `Ok` means stop for good; `Err` asks for a reconnect.
fn monitor(config: &Config, tx: &Sender<Update>, stop: &AtomicBool) -> Result<(), String> {
    let mut socket = open(config)?;
    socket
        .get_ref()
        .set_read_timeout(Some(READ_SLICE))
        .map_err(|e| e.to_string())?;
    if tx.send(Update::Connected).is_err() {
        goodbye(&mut socket);
        return Ok(());
    }

    let mut pending: HashMap<String, &'static str> = HashMap::new();
    let mut next_id = 0u64;
    let mut next_poll = Instant::now();
    let mut next_owners = Instant::now();
    loop {
        if stop.load(Ordering::SeqCst) {
            goodbye(&mut socket);
            return Ok(());
        }
        let now = Instant::now();
        let mut due = Vec::new();
        if now >= next_poll {
            due.extend([
                ("health", json!({})),
                ("state", json!({})),
                ("spans.recent", json!({"limit": RECENT_TURNS})),
            ]);
            next_poll = now + POLL_EVERY;
        }
        if now >= next_owners {
            due.push(("mic.owners", json!({})));
            next_owners = now + OWNERS_EVERY;
        }
        for (method, params) in due {
            // Skip a poll whose previous answer has not arrived yet.
            if pending.values().any(|m| *m == method) {
                continue;
            }
            next_id += 1;
            let id = format!("m{next_id}");
            send(&mut socket, &protocol::request(&id, method, params))?;
            pending.insert(id, method);
        }

        let Some(frame) = read_frame(&mut socket)? else {
            continue;
        };
        let update = match frame {
            Frame::Event { name, data } if name == "state.changed" => Some(Update::State {
                state: data["state"].as_str().unwrap_or_default().to_string(),
                detail: data["detail"].as_str().unwrap_or_default().to_string(),
            }),
            Frame::Event { .. } => None,
            Frame::Response { id, result } => match (pending.remove(&id), result) {
                (Some(method), Ok(value)) => decode(method, value),
                // `mic.owners` is unavailable while the audio manager is down; not fatal.
                (Some(_), Err(_)) | (None, _) => None,
            },
        };
        if let Some(update) = update
            && tx.send(update).is_err()
        {
            goodbye(&mut socket);
            return Ok(());
        }
    }
}

fn decode(method: &str, value: Value) -> Option<Update> {
    match method {
        "health" => serde_json::from_value(value).ok().map(Update::Health),
        "state" => serde_json::from_value(value).ok().map(Update::Mic),
        "spans.recent" => serde_json::from_value(value).ok().map(Update::Turns),
        "mic.owners" => serde_json::from_value::<Vec<Owner>>(value["owners"].clone())
            .ok()
            .map(Update::Owners),
        _ => None,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn decodes_each_polled_method() {
        let health = decode(
            "health",
            json!({"ok": true, "voice_loop": true, "turns": 3, "state": "idle"}),
        );
        assert!(matches!(health, Some(Update::Health(h)) if h.voice_loop && h.turns == 3));

        let mic = decode(
            "state",
            json!({"indicator": "idle", "mic": "friday_listening", "mic_detail": ""}),
        );
        assert!(matches!(mic, Some(Update::Mic(m)) if m.mic == "friday_listening"));

        let owners = decode(
            "mic.owners",
            json!({"owners": [{"label": "zoom", "tier": "CALL", "priority": 1, "preempts_friday": true}]}),
        );
        assert!(matches!(owners, Some(Update::Owners(o)) if o.len() == 1 && o[0].preempts_friday));

        let turns = decode(
            "spans.recent",
            json!({"turns": [{"transcript": "hi", "reply": "hello"}], "total": 9}),
        );
        assert!(
            matches!(turns, Some(Update::Turns(t)) if t.total == 9 && t.turns[0].reply == "hello")
        );

        assert_eq!(decode("ask", json!({})), None);
    }

    /// Against a live gateway: `FRIDAY_TEST_GATEWAY_URL` and `FRIDAY_GATEWAY_TOKEN`.
    /// Skipped when the URL is unset, so `cargo test` stays offline.
    #[test]
    fn live_monitor_and_ask_round_trip() {
        let Ok(url) = std::env::var("FRIDAY_TEST_GATEWAY_URL") else {
            return;
        };
        let config = Config {
            url,
            ..Config::from_env()
        };

        let monitor = spawn_monitor(config.clone());
        let updates = &monitor.updates;
        let deadline = Instant::now() + Duration::from_secs(10);
        let (mut connected, mut health, mut turns) = (false, false, false);
        while Instant::now() < deadline && !(connected && health && turns) {
            match updates.recv_timeout(Duration::from_millis(200)) {
                Ok(Update::Connected) => connected = true,
                Ok(Update::Health(_)) => health = true,
                Ok(Update::Turns(_)) => turns = true,
                Ok(Update::Disconnected(reason)) => panic!("monitor disconnected: {reason}"),
                _ => {}
            }
        }
        assert!(
            connected && health && turns,
            "connected={connected} health={health} turns={turns}"
        );

        let reply: protocol::AskReply = call_as(
            &config,
            "ask",
            json!({"text": "ping from rust", "speak": false}),
            ASK_TIMEOUT,
        )
        .unwrap();
        assert!(reply.reply.contains("ping from rust"), "{reply:?}");
        assert!(reply.error.is_empty(), "{reply:?}");

        let refused = call(
            &Config {
                token: Some("wrong".into()),
                ..config
            },
            "health",
            json!({}),
            SAY_TIMEOUT,
        );
        assert!(refused.unwrap_err().contains("unauthorized"));

        let started = Instant::now();
        monitor.shutdown(Duration::from_secs(2));
        assert!(
            started.elapsed() < Duration::from_millis(500),
            "shutdown took {:?}",
            started.elapsed()
        );
    }

    #[test]
    fn default_url_follows_the_daemon_host_and_port() {
        assert_eq!(default_url(None, None), "ws://127.0.0.1:8766");
        assert_eq!(
            default_url(Some("0.0.0.0".into()), Some("9000".into())),
            "ws://127.0.0.1:9000"
        );
        assert_eq!(default_url(Some("fd7a::1".into()), None), "ws://[fd7a::1]:8766");
    }

    #[test]
    fn open_without_token_explains_how_to_get_one() {
        let config = Config {
            url: default_url(None, None),
            token: None,
        };
        let error = open(&config).unwrap_err();
        assert!(error.contains("FRIDAY_GATEWAY_TOKEN"), "{error}");
    }
}
