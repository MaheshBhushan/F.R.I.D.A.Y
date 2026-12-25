//! What the window shows, kept apart from GPUI so it can be tested directly.

use crate::gateway::Update;
use crate::protocol::{AskReply, Health, MicState, Owner, TurnRecord};

/// After this many turn polls an answered ask is dropped even if its turn
/// never showed up (the daemon restarted and its history went with it).
const ASK_GRACE_POLLS: u8 = 5;

#[derive(Clone, Debug, PartialEq)]
pub enum Link {
    Connecting,
    Online,
    Offline(String),
}

#[derive(Clone, Debug, PartialEq)]
pub enum AskStatus {
    Waiting,
    Answered(AskReply),
    /// The gateway refused or never answered; no turn exists for it.
    Failed(String),
}

/// An `ask` sent from this window, shown until the daemon's own turn list has it.
#[derive(Clone, Debug, PartialEq)]
pub struct LocalAsk {
    pub id: u64,
    pub text: String,
    pub status: AskStatus,
    total_at_send: u32,
    polls_since_answer: u8,
}

#[derive(Debug, PartialEq)]
pub struct Model {
    pub link: Link,
    pub state: String,
    pub detail: String,
    pub health: Option<Health>,
    pub mic: Option<MicState>,
    pub owners: Vec<Owner>,
    pub turns: Vec<TurnRecord>,
    pub total_turns: u32,
    pub asks: Vec<LocalAsk>,
    next_ask: u64,
}

impl Default for Model {
    fn default() -> Self {
        Self {
            link: Link::Connecting,
            state: String::new(),
            detail: String::new(),
            health: None,
            mic: None,
            owners: Vec::new(),
            turns: Vec::new(),
            total_turns: 0,
            asks: Vec::new(),
            next_ask: 0,
        }
    }
}

impl Model {
    pub fn apply(&mut self, update: Update) {
        match update {
            Update::Connecting => {
                if !matches!(self.link, Link::Offline(_)) {
                    self.link = Link::Connecting;
                }
            }
            Update::Connected => self.link = Link::Online,
            Update::Disconnected(reason) => {
                self.link = Link::Offline(reason);
                self.health = None;
                self.mic = None;
                self.owners.clear();
                self.state.clear();
                self.detail.clear();
            }
            Update::State { state, detail } => {
                self.state = state;
                self.detail = detail;
            }
            Update::Health(health) => {
                if self.state.is_empty() {
                    self.state = health.state.clone();
                }
                self.health = Some(health);
            }
            Update::Mic(mic) => self.mic = Some(mic),
            Update::Owners(owners) => self.owners = owners,
            Update::Turns(recent) => {
                self.turns = recent.turns;
                self.total_turns = recent.total;
                self.retire_answered_asks();
            }
        }
    }

    pub fn begin_ask(&mut self, text: String) -> u64 {
        self.asks
            .retain(|ask| !matches!(ask.status, AskStatus::Failed(_)));
        self.next_ask += 1;
        self.asks.push(LocalAsk {
            id: self.next_ask,
            text,
            status: AskStatus::Waiting,
            total_at_send: self.total_turns,
            polls_since_answer: 0,
        });
        self.next_ask
    }

    pub fn finish_ask(&mut self, id: u64, result: Result<AskReply, String>) {
        if let Some(ask) = self.asks.iter_mut().find(|ask| ask.id == id) {
            ask.status = match result {
                Ok(reply) => AskStatus::Answered(reply),
                Err(error) => AskStatus::Failed(error),
            };
        }
    }

    pub fn waiting(&self) -> bool {
        self.asks.iter().any(|ask| ask.status == AskStatus::Waiting)
    }

    /// An answered ask is already a turn on the daemon; once the polled list
    /// shows it, the local copy would only duplicate it.
    fn retire_answered_asks(&mut self) {
        let turns = &self.turns;
        let total = self.total_turns;
        self.asks.retain_mut(|ask| {
            if !matches!(ask.status, AskStatus::Answered(_)) {
                return true;
            }
            ask.polls_since_answer += 1;
            let listed =
                total > ask.total_at_send && turns.iter().any(|t| t.transcript == ask.text);
            !listed && ask.polls_since_answer < ASK_GRACE_POLLS
        });
    }
}

/// `125.0` -> `2m 5s`; hours appear once they matter.
pub fn uptime(seconds: f64) -> String {
    let total = seconds.max(0.0) as u64;
    let (h, m, s) = (total / 3600, total / 60 % 60, total % 60);
    match (h, m) {
        (0, 0) => format!("{s}s"),
        (0, _) => format!("{m}m {s}s"),
        _ => format!("{h}h {m}m"),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::protocol::RecentTurns;

    fn turn(transcript: &str, reply: &str) -> TurnRecord {
        TurnRecord {
            transcript: transcript.into(),
            reply: reply.into(),
            ..Default::default()
        }
    }

    fn turns(total: u32, list: Vec<TurnRecord>) -> Update {
        Update::Turns(RecentTurns { turns: list, total })
    }

    #[test]
    fn answered_ask_is_retired_once_the_daemon_lists_its_turn() {
        let mut model = Model::default();
        model.apply(turns(2, vec![turn("a", "x"), turn("b", "y")]));
        let id = model.begin_ask("what branch".into());
        assert!(model.waiting());

        // A poll that predates the answer must not drop a waiting ask.
        model.apply(turns(2, vec![turn("a", "x"), turn("b", "y")]));
        assert_eq!(model.asks.len(), 1);

        model.finish_ask(
            id,
            Ok(AskReply {
                reply: "main".into(),
                ..Default::default()
            }),
        );
        assert!(!model.waiting());
        model.apply(turns(
            3,
            vec![turn("a", "x"), turn("b", "y"), turn("what branch", "main")],
        ));
        assert!(model.asks.is_empty());
    }

    #[test]
    fn an_older_turn_with_the_same_text_does_not_retire_a_new_ask() {
        let mut model = Model::default();
        model.apply(turns(1, vec![turn("status", "fine")]));
        let id = model.begin_ask("status".into());
        model.finish_ask(id, Ok(AskReply::default()));
        model.apply(turns(1, vec![turn("status", "fine")]));
        assert_eq!(model.asks.len(), 1);
    }

    #[test]
    fn answered_ask_expires_if_its_turn_never_appears() {
        let mut model = Model::default();
        let id = model.begin_ask("hello".into());
        model.finish_ask(id, Ok(AskReply::default()));
        for _ in 0..ASK_GRACE_POLLS {
            model.apply(turns(0, vec![]));
        }
        assert!(model.asks.is_empty());
    }

    #[test]
    fn failed_asks_stay_until_the_next_ask() {
        let mut model = Model::default();
        let id = model.begin_ask("hi".into());
        model.finish_ask(id, Err("unavailable: voice loop not running".into()));
        model.apply(turns(0, vec![]));
        assert!(matches!(model.asks[0].status, AskStatus::Failed(_)));
        model.begin_ask("again".into());
        assert_eq!(model.asks.len(), 1);
        assert_eq!(model.asks[0].text, "again");
    }

    #[test]
    fn disconnect_clears_live_status_but_keeps_history() {
        let mut model = Model::default();
        model.apply(Update::Connected);
        model.apply(Update::State {
            state: "thinking".into(),
            detail: String::new(),
        });
        model.apply(Update::Health(Health {
            voice_loop: true,
            ..Default::default()
        }));
        model.apply(turns(1, vec![turn("a", "b")]));
        model.apply(Update::Disconnected("connection lost".into()));
        assert_eq!(model.link, Link::Offline("connection lost".into()));
        assert!(model.health.is_none());
        assert!(model.state.is_empty());
        assert_eq!(model.turns.len(), 1);
        // Reconnect attempts keep showing why the link went down.
        model.apply(Update::Connecting);
        assert!(matches!(model.link, Link::Offline(_)));
    }

    #[test]
    fn health_seeds_state_until_an_event_arrives() {
        let mut model = Model::default();
        model.apply(Update::Health(Health {
            state: "idle".into(),
            ..Default::default()
        }));
        assert_eq!(model.state, "idle");
        model.apply(Update::State {
            state: "listening".into(),
            detail: String::new(),
        });
        model.apply(Update::Health(Health {
            state: "idle".into(),
            ..Default::default()
        }));
        assert_eq!(model.state, "listening");
    }

    #[test]
    fn uptime_reads_naturally() {
        assert_eq!(uptime(42.4), "42s");
        assert_eq!(uptime(125.0), "2m 5s");
        assert_eq!(uptime(3.0 * 3600.0 + 61.0), "3h 1m");
    }
}
