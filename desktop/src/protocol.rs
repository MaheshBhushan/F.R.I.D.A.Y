//! The FRIDAY gateway wire format (`src/friday/gateway/protocol.py`).
//!
//! Three JSON shapes, told apart by which key is present:
//!
//! ```text
//! request   {"id": "7", "method": "health", "params": {}}
//! response  {"id": "7", "ok": true,  "result": {...}}
//!           {"id": "7", "ok": false, "error": {"code": "...", "message": "..."}}
//! event     {"event": "state.changed", "data": {...}}
//! ```

use serde::Deserialize;
use serde_json::{Value, json};

/// The only protocol version the gateway speaks today.
pub const PROTOCOL: u32 = 1;

pub const CLIENT_NAME: &str = "friday-desktop";

pub fn request(id: &str, method: &str, params: Value) -> String {
    json!({"id": id, "method": method, "params": params}).to_string()
}

pub fn connect(id: &str, token: &str) -> String {
    request(
        id,
        "connect",
        json!({
            "min_protocol": PROTOCOL,
            "max_protocol": PROTOCOL,
            "auth": {"token": token},
            "client": {"name": CLIENT_NAME, "version": env!("CARGO_PKG_VERSION")},
        }),
    )
}

#[derive(Clone, Debug, Deserialize, PartialEq)]
pub struct GatewayError {
    pub code: String,
    pub message: String,
}

impl std::fmt::Display for GatewayError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{}: {}", self.code, self.message)
    }
}

#[derive(Clone, Debug, PartialEq)]
pub enum Frame {
    /// `id` is "-" when the gateway could not parse the request it answers.
    Response {
        id: String,
        result: Result<Value, GatewayError>,
    },
    Event {
        name: String,
        data: Value,
    },
}

pub fn parse_frame(raw: &str) -> Result<Frame, String> {
    let value: Value = serde_json::from_str(raw).map_err(|e| format!("bad frame: {e}"))?;
    if let Some(name) = value.get("event").and_then(Value::as_str) {
        let data = value.get("data").cloned().unwrap_or(Value::Null);
        return Ok(Frame::Event {
            name: name.to_string(),
            data,
        });
    }
    let id = value
        .get("id")
        .and_then(Value::as_str)
        .ok_or("frame has neither 'event' nor 'id'")?
        .to_string();
    let result = if value.get("ok").and_then(Value::as_bool) == Some(true) {
        Ok(value.get("result").cloned().unwrap_or(Value::Null))
    } else {
        let error = value.get("error").cloned().unwrap_or(Value::Null);
        Err(
            serde_json::from_value(error).unwrap_or_else(|_| GatewayError {
                code: "internal".into(),
                message: "malformed error response".into(),
            }),
        )
    };
    Ok(Frame::Response { id, result })
}

/// `health`: liveness, as `friday status` shows it.
#[derive(Clone, Debug, Default, Deserialize, PartialEq)]
#[serde(default)]
pub struct Health {
    pub uptime_s: f64,
    pub state: String,
    pub voice_loop: bool,
    pub clients: u32,
    pub turns: u32,
    pub invalidated: u32,
}

/// `state`: the indicator plus who holds the microphone.
#[derive(Clone, Debug, Default, Deserialize, PartialEq)]
#[serde(default)]
pub struct MicState {
    pub indicator: String,
    pub mic: String,
    pub mic_detail: String,
}

/// One entry of `mic.owners`: an app that currently outranks FRIDAY.
#[derive(Clone, Debug, Default, Deserialize, PartialEq)]
#[serde(default)]
pub struct Owner {
    pub label: String,
    pub tier: String,
    pub priority: i64,
    pub preempts_friday: bool,
}

/// One entry of `spans.recent`: a finished turn, spoken or asked.
#[derive(Clone, Debug, Default, Deserialize, PartialEq)]
#[serde(default)]
pub struct TurnRecord {
    pub transcript: String,
    pub tier: String,
    pub reply: String,
    pub error: String,
    pub preempted: bool,
}

#[derive(Clone, Debug, Default, Deserialize, PartialEq)]
#[serde(default)]
pub struct RecentTurns {
    pub turns: Vec<TurnRecord>,
    pub total: u32,
}

/// The reply to `ask`.
#[derive(Clone, Debug, Default, Deserialize, PartialEq)]
#[serde(default)]
pub struct AskReply {
    pub tier: String,
    pub reply: String,
    pub error: String,
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_success_error_and_event_frames() {
        let ok = parse_frame(r#"{"id":"3","ok":true,"result":{"state":"idle"}}"#).unwrap();
        assert_eq!(
            ok,
            Frame::Response {
                id: "3".into(),
                result: Ok(json!({"state": "idle"}))
            }
        );

        let err = parse_frame(
            r#"{"id":"4","ok":false,"error":{"code":"unavailable","message":"voice loop not running"}}"#,
        )
        .unwrap();
        let Frame::Response {
            result: Err(error), ..
        } = err
        else {
            panic!("expected an error")
        };
        assert_eq!(error.code, "unavailable");
        assert_eq!(error.to_string(), "unavailable: voice loop not running");

        let event =
            parse_frame(r#"{"event":"state.changed","data":{"state":"thinking","detail":""}}"#)
                .unwrap();
        assert_eq!(
            event,
            Frame::Event {
                name: "state.changed".into(),
                data: json!({"state": "thinking", "detail": ""})
            }
        );
    }

    #[test]
    fn rejects_frames_without_id_or_event() {
        assert!(parse_frame(r#"{"ok":true}"#).is_err());
        assert!(parse_frame("not json").is_err());
    }

    #[test]
    fn connect_carries_token_and_protocol_window() {
        let frame: Value = serde_json::from_str(&connect("c", "secret")).unwrap();
        assert_eq!(frame["method"], "connect");
        assert_eq!(frame["params"]["auth"]["token"], "secret");
        assert_eq!(frame["params"]["min_protocol"], PROTOCOL);
        assert_eq!(frame["params"]["max_protocol"], PROTOCOL);
    }

    #[test]
    fn typed_results_tolerate_missing_fields() {
        let health: Health =
            serde_json::from_value(json!({"voice_loop": true, "turns": 4})).unwrap();
        assert!(health.voice_loop);
        assert_eq!(health.turns, 4);
        assert_eq!(health.state, "");
    }
}
