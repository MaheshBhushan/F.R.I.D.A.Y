//! The main window: live status on the left, the conversation on the right,
//! and a composer that asks or says through the gateway.

use std::time::Duration;

use gpui_kit::component::button::{Button, ButtonVariants as _};
use gpui_kit::component::input::{Input, InputEvent, InputState};
use gpui_kit::component::switch::Switch;
use gpui_kit::component::tag::Tag;
use gpui_kit::component::{ActiveTheme as _, Disableable as _, Sizable as _, h_flex, v_flex};
use gpui_kit::prelude::FluentBuilder as _;
use gpui_kit::*;
use serde_json::json;

use crate::gateway::{self, Config, Monitor};
use crate::model::{AskStatus, Link, Model, uptime};
use crate::protocol::{AskReply, TurnRecord};

actions!(friday, [Quit]);

/// How often the window drains the monitor thread's updates.
const TICK: Duration = Duration::from_millis(150);

pub fn bind_keys(cx: &mut App) {
    cx.bind_keys([KeyBinding::new("secondary-q", Quit, None)]);
}

pub struct FridayApp {
    config: Config,
    monitor: Monitor,
    model: Model,
    composer: Entity<InputState>,
    speak: bool,
    notice: Option<SharedString>,
    conversation_scroll: ScrollHandle,
    shown_entries: usize,
    _subscriptions: Vec<Subscription>,
}

impl FridayApp {
    pub fn new(window: &mut Window, cx: &mut Context<Self>) -> Self {
        let config = Config::from_env();
        let monitor = gateway::spawn_monitor(config.clone());

        let composer = cx.new(|cx| {
            InputState::new(window, cx)
                .placeholder("Ask FRIDAY…   Enter asks · Ctrl+Enter says it aloud")
        });
        let subscriptions = vec![cx.subscribe_in(&composer, window, Self::on_composer_event)];
        composer.update(cx, |composer, cx| composer.focus(window, cx));

        cx.spawn(async move |this, cx| {
            loop {
                cx.background_executor().timer(TICK).await;
                if this.update(cx, |this, cx| this.tick(cx)).is_err() {
                    break;
                }
            }
        })
        .detach();

        Self {
            config,
            monitor,
            model: Model::default(),
            composer,
            speak: false,
            notice: None,
            conversation_scroll: ScrollHandle::new(),
            shown_entries: 0,
            _subscriptions: subscriptions,
        }
    }

    fn tick(&mut self, cx: &mut Context<Self>) {
        let mut changed = false;
        for update in self.monitor.updates.try_iter() {
            self.model.apply(update);
            changed = true;
        }
        if changed {
            cx.notify();
        }
    }

    fn on_composer_event(
        &mut self,
        _: &Entity<InputState>,
        event: &InputEvent,
        window: &mut Window,
        cx: &mut Context<Self>,
    ) {
        if let InputEvent::PressEnter { secondary, .. } = event {
            if *secondary {
                self.say(window, cx);
            } else {
                self.ask(window, cx);
            }
        }
    }

    /// The composer's text, cleared; `None` when there is nothing to send.
    fn take_text(&mut self, window: &mut Window, cx: &mut Context<Self>) -> Option<String> {
        let text = self.composer.read(cx).value().trim().to_string();
        if text.is_empty() {
            return None;
        }
        self.composer
            .update(cx, |composer, cx| composer.set_value("", window, cx));
        Some(text)
    }

    fn ask(&mut self, window: &mut Window, cx: &mut Context<Self>) {
        let Some(text) = self.take_text(window, cx) else {
            return;
        };
        let id = self.model.begin_ask(text.clone());
        self.notice = None;
        cx.notify();

        let config = self.config.clone();
        let speak = self.speak;
        cx.spawn(async move |this, cx| {
            let reply = cx
                .background_executor()
                .spawn(async move {
                    gateway::call_as::<AskReply>(
                        &config,
                        "ask",
                        json!({"text": text, "speak": speak}),
                        gateway::ASK_TIMEOUT,
                    )
                })
                .await;
            let _ = this.update(cx, |this, cx| {
                this.model.finish_ask(id, reply);
                cx.notify();
            });
        })
        .detach();
    }

    fn say(&mut self, window: &mut Window, cx: &mut Context<Self>) {
        let Some(text) = self.take_text(window, cx) else {
            return;
        };
        self.notice = Some(format!("Saying “{text}”…").into());
        cx.notify();

        let config = self.config.clone();
        cx.spawn(async move |this, cx| {
            let spoken = text.clone();
            let result = cx
                .background_executor()
                .spawn(async move {
                    gateway::call(
                        &config,
                        "say",
                        json!({"text": spoken}),
                        gateway::SAY_TIMEOUT,
                    )
                })
                .await;
            let _ = this.update(cx, |this, cx| {
                this.notice = Some(match result {
                    Ok(_) => format!("Said “{text}”").into(),
                    Err(error) => format!("Could not say it: {error}").into(),
                });
                cx.notify();
            });
        })
        .detach();
    }

    fn render_header(&self, cx: &mut Context<Self>) -> impl IntoElement {
        let theme = cx.theme();
        let (link_text, link_color) = match &self.model.link {
            Link::Online => (self.config.url.clone(), theme.muted_foreground),
            Link::Connecting => ("connecting…".to_string(), theme.muted_foreground),
            Link::Offline(reason) => (format!("offline: {reason}"), theme.danger),
        };
        let state = (!self.model.state.is_empty()).then(|| self.model.state.clone());
        h_flex()
            .px_4()
            .py_3()
            .gap_3()
            .border_b_1()
            .border_color(theme.border)
            .child(
                div()
                    .font_weight(FontWeight::BOLD)
                    .text_lg()
                    .child("F.R.I.D.A.Y"),
            )
            .when_some(state, |row, state| row.child(state_tag(&state)))
            .when(!self.model.detail.is_empty(), |row| {
                row.child(
                    div()
                        .text_sm()
                        .text_color(theme.muted_foreground)
                        .child(self.model.detail.clone()),
                )
            })
            .child(div().flex_1())
            .child(
                div()
                    .text_sm()
                    .truncate()
                    .max_w(px(420.))
                    .text_color(link_color)
                    .child(link_text),
            )
    }

    fn render_status(&self, cx: &mut Context<Self>) -> impl IntoElement {
        let theme = cx.theme();
        let health = self.model.health.as_ref();
        let mic = self.model.mic.as_ref();

        let voice = match health {
            Some(h) if h.voice_loop => ("up".to_string(), theme.success),
            Some(_) => ("DOWN".to_string(), theme.danger),
            None => ("—".to_string(), theme.muted_foreground),
        };
        let mic_value = mic
            .map(|m| m.mic.replace('_', " "))
            .unwrap_or_else(|| "—".into());
        let mic_detail = mic
            .map(|m| m.mic_detail.clone())
            .filter(|d| !d.is_empty() && d != "microphone free");
        let turns = health.map(|h| {
            if h.invalidated > 0 {
                format!("{} ({} preempted)", h.turns, h.invalidated)
            } else {
                h.turns.to_string()
            }
        });

        v_flex()
            .w(px(260.))
            .flex_none()
            .p_4()
            .gap_2()
            .border_r_1()
            .border_color(theme.border)
            .child(section_title("Status", cx))
            .child(status_row("Voice loop", voice.0, voice.1, cx))
            .child(status_row("Microphone", mic_value, theme.foreground, cx))
            .when_some(mic_detail, |col, detail| {
                col.child(
                    div()
                        .text_xs()
                        .text_color(theme.muted_foreground)
                        .child(detail),
                )
            })
            .child(status_row(
                "Uptime",
                health
                    .map(|h| uptime(h.uptime_s))
                    .unwrap_or_else(|| "—".into()),
                theme.foreground,
                cx,
            ))
            .child(status_row(
                "Turns",
                turns.unwrap_or_else(|| "—".into()),
                theme.foreground,
                cx,
            ))
            .child(status_row(
                "Clients",
                health
                    .map(|h| h.clients.to_string())
                    .unwrap_or_else(|| "—".into()),
                theme.foreground,
                cx,
            ))
            .when(!self.model.owners.is_empty(), |col| {
                col.child(div().h(px(8.)))
                    .child(section_title("Mic owners", cx))
                    .children(self.model.owners.iter().map(|owner| {
                        h_flex()
                            .gap_2()
                            .text_sm()
                            .child(div().flex_1().truncate().child(owner.label.clone()))
                            .child(
                                if owner.preempts_friday {
                                    Tag::warning()
                                } else {
                                    Tag::secondary()
                                }
                                .xsmall()
                                .child(owner.tier.clone()),
                            )
                    }))
            })
    }

    fn render_conversation(&mut self, cx: &mut Context<Self>) -> impl IntoElement {
        let entries = self.model.turns.len() + self.model.asks.len();
        if entries != self.shown_entries {
            self.shown_entries = entries;
            self.conversation_scroll.scroll_to_bottom();
        }

        let body = if entries == 0 {
            div()
                .size_full()
                .flex()
                .items_center()
                .justify_center()
                .text_color(cx.theme().muted_foreground)
                .child(match self.model.link {
                    Link::Online => "No turns yet. Speak the wake word, or ask below.",
                    _ => "Waiting for the FRIDAY gateway…",
                })
                .into_any_element()
        } else {
            let turns = self
                .model
                .turns
                .iter()
                .map(|turn| render_turn(turn, cx).into_any_element());
            let asks = self.model.asks.iter().map(|ask| {
                let (reply, tier) = match &ask.status {
                    AskStatus::Waiting => (Reply::Waiting, String::new()),
                    AskStatus::Answered(r) => (
                        Reply::from_outcome(&r.reply, &r.error, false),
                        r.tier.clone(),
                    ),
                    AskStatus::Failed(error) => (Reply::Failed(error.clone()), String::new()),
                };
                exchange(ask.text.clone(), reply, tier, cx).into_any_element()
            });
            v_flex()
                .gap_3()
                .p_4()
                .children(turns.chain(asks).collect::<Vec<_>>())
                .into_any_element()
        };

        div()
            .id("conversation")
            .flex_1()
            .overflow_y_scroll()
            .track_scroll(&self.conversation_scroll)
            .child(body)
    }

    fn render_composer(&self, cx: &mut Context<Self>) -> impl IntoElement {
        let theme = cx.theme();
        let online = self.model.link == Link::Online;
        v_flex()
            .p_3()
            .gap_2()
            .border_t_1()
            .border_color(theme.border)
            .when_some(self.notice.clone(), |col, notice| {
                col.child(
                    div()
                        .text_sm()
                        .text_color(theme.muted_foreground)
                        .child(notice),
                )
            })
            .child(
                h_flex()
                    .gap_2()
                    .child(div().flex_1().child(Input::new(&self.composer)))
                    .child(
                        Switch::new("speak")
                            .checked(self.speak)
                            .label("Speak reply")
                            .on_click(cx.listener(|this, checked: &bool, _, cx| {
                                this.speak = *checked;
                                cx.notify();
                            })),
                    )
                    .child(
                        Button::new("ask")
                            .primary()
                            .label("Ask")
                            .loading(self.model.waiting())
                            .disabled(!online)
                            .on_click(cx.listener(|this, _, window, cx| this.ask(window, cx))),
                    )
                    .child(
                        Button::new("say")
                            .ghost()
                            .label("Say")
                            .disabled(!online)
                            .on_click(cx.listener(|this, _, window, cx| this.say(window, cx))),
                    ),
            )
    }
}

impl Render for FridayApp {
    fn render(&mut self, _window: &mut Window, cx: &mut Context<Self>) -> impl IntoElement {
        let theme = cx.theme();
        let (background, foreground) = (theme.background, theme.foreground);
        v_flex()
            .size_full()
            .bg(background)
            .text_color(foreground)
            .on_action(cx.listener(|_, _: &Quit, _, cx| cx.quit()))
            .child(self.render_header(cx))
            .child(
                h_flex()
                    .flex_1()
                    .min_h_0()
                    .items_start()
                    .child(self.render_status(cx))
                    .child(
                        v_flex()
                            .flex_1()
                            .h_full()
                            .min_w_0()
                            .child(self.render_conversation(cx)),
                    ),
            )
            .child(self.render_composer(cx))
    }
}

/// The indicator states from `friday.voice.indicator.State`.
fn state_tag(state: &str) -> Tag {
    let tag = match state {
        "listening" => Tag::info(),
        "thinking" => Tag::warning(),
        "talking" => Tag::success(),
        "suspended" => Tag::danger(),
        _ => Tag::secondary(),
    };
    tag.small().child(state.to_string())
}

fn section_title(title: &'static str, cx: &App) -> impl IntoElement {
    div()
        .text_xs()
        .font_weight(FontWeight::SEMIBOLD)
        .text_color(cx.theme().muted_foreground)
        .child(title.to_uppercase())
}

fn status_row(label: &'static str, value: String, color: Hsla, cx: &App) -> impl IntoElement {
    h_flex()
        .gap_2()
        .text_sm()
        .child(
            div()
                .w(px(90.))
                .text_color(cx.theme().muted_foreground)
                .child(label),
        )
        .child(div().flex_1().truncate().text_color(color).child(value))
}

/// FRIDAY's side of one exchange.
enum Reply {
    Text(String),
    Failed(String),
    /// A finished turn that produced nothing to say (a bare wake word, a reflex).
    Empty,
    Preempted,
    /// An ask from this window that has not been answered yet.
    Waiting,
}

impl Reply {
    fn from_outcome(reply: &str, error: &str, preempted: bool) -> Self {
        if preempted {
            Reply::Preempted
        } else if !error.is_empty() {
            Reply::Failed(error.to_string())
        } else if !reply.is_empty() {
            Reply::Text(reply.to_string())
        } else {
            Reply::Empty
        }
    }
}

fn render_turn(turn: &TurnRecord, cx: &App) -> impl IntoElement {
    let reply = Reply::from_outcome(&turn.reply, &turn.error, turn.preempted);
    exchange(turn.transcript.clone(), reply, turn.tier.clone(), cx)
}

/// One user line and FRIDAY's answer, with the routing tier when known.
fn exchange(prompt: String, reply: Reply, tier: String, cx: &App) -> impl IntoElement {
    let theme = cx.theme();
    let prompt = if prompt.is_empty() {
        "(wake word only)".to_string()
    } else {
        prompt
    };
    let failed = matches!(reply, Reply::Failed(_) | Reply::Preempted);
    let (text, muted) = match reply {
        Reply::Text(text) => (text, false),
        Reply::Failed(error) => (error, true),
        Reply::Empty => ("no reply".to_string(), true),
        Reply::Preempted => ("preempted: the microphone was taken".to_string(), true),
        Reply::Waiting => ("thinking…".to_string(), true),
    };
    let tier = (!tier.is_empty()).then_some(tier);
    v_flex()
        .gap_1()
        .child(
            h_flex().justify_end().child(
                div()
                    .max_w(relative(0.8))
                    .px_3()
                    .py_2()
                    .rounded_lg()
                    .bg(theme.secondary)
                    .child(prompt),
            ),
        )
        .child(
            h_flex()
                .gap_2()
                .items_start()
                .child(
                    div()
                        .max_w(relative(0.8))
                        .px_3()
                        .py_2()
                        .rounded_lg()
                        .border_1()
                        .border_color(if failed { theme.danger } else { theme.border })
                        .text_color(if muted {
                            theme.muted_foreground
                        } else {
                            theme.foreground
                        })
                        .child(text),
                )
                .when_some(tier, |row, tier| {
                    row.child(Tag::secondary().xsmall().outline().child(tier))
                }),
        )
}
