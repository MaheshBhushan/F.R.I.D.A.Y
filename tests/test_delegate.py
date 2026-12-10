"""Routing: which requests become coding-agent sessions, and where they run.

Every test pins the checkout map, so the real `~/.friday/projects.toml` cannot
change the answers.
"""

from __future__ import annotations

import asyncio

import pytest

from friday import delegate


@pytest.fixture(autouse=True)
def projects(tmp_path, monkeypatch):
    root = tmp_path / "checkouts"
    for name in ("alpha", "beta"):
        (root / name).mkdir(parents=True)
    monkeypatch.setattr(delegate, "CONFIG_PATH", tmp_path / "absent.toml")
    monkeypatch.setattr(
        delegate,
        "DEFAULT_PROJECTS",
        {
            "alpha": {"path": str(root / "alpha"), "words": ["alpha", "the alpha service"]},
            "beta": {"path": str(root / "beta"), "words": ["beta"]},
        },
    )
    monkeypatch.delenv(delegate.DISABLE_ENV, raising=False)
    monkeypatch.delenv("FRIDAY_DELEGATE_AGENT", raising=False)
    monkeypatch.setattr(delegate, "_LAST_CWD", "")
    monkeypatch.setattr(delegate, "_PROJECTS", None)
    return root


def test_a_work_verb_and_a_project_delegate():
    plan = delegate.plan("fix the retry loop in alpha and run the tests")
    assert plan is not None
    assert plan.cwd.endswith("/alpha")
    assert plan.agent == delegate.DEFAULT_AGENT
    assert plan.reason.startswith("work-verb:")


def test_a_lookup_is_not_a_job():
    assert delegate.plan("how much disk is free") is None
    assert delegate.plan("what is the alpha status") is None


def test_a_work_verb_without_a_known_project_stays_with_the_model():
    assert delegate.plan("refactor the retry loop") is None


def test_a_delegate_phrase_needs_no_work_verb_and_picks_the_named_agent():
    plan = delegate.plan("hand this off to omp in beta")
    assert plan is not None
    assert plan.agent == "omp"
    assert plan.reason.startswith("explicit:")


@pytest.mark.parametrize("question", [
    "did we fix the retry loop in alpha",
    "what is the port for the alpha dashboard",
    "what is the status of the alpha build",
    "how much does claude cost per month",
    "check my claude limits for today",
    "review my notes for the beta release",
    "is the alpha build green yet",
])
def test_questions_and_agent_mentions_stay_with_the_model(question):
    # Delegation starts an agent with approvals bypassed that commits: a
    # question routed there is a write the user never asked for.
    assert delegate.plan(question) is None


def test_a_work_verb_must_lead_but_politeness_is_allowed():
    assert delegate.plan("can you refactor the retry loop in alpha") is not None
    assert delegate.plan("please build the csv export for beta") is not None
    assert delegate.plan("the alpha tests need someone to fix them") is None


def test_explicit_delegation_without_a_project_uses_the_last_checkout(projects):
    delegate._LAST_CWD = str(projects / "beta")
    plan = delegate.plan("delegate this to claude")
    assert plan is not None
    assert plan.cwd == str(projects / "beta")


def test_short_turns_and_the_off_switch():
    assert delegate.plan("fix alpha") is None  # under the word floor
    with pytest.MonkeyPatch.context() as mp:
        mp.setenv(delegate.DISABLE_ENV, "0")
        assert delegate.plan("fix the retry loop in alpha and run tests") is None


def test_the_prompt_carries_the_checkout_and_the_verbatim_task():
    plan = delegate.plan("fix the retry loop in alpha and run the tests")
    assert plan.cwd in plan.prompt
    assert "fix the retry loop in alpha" in plan.prompt
    assert plan.argv[0] == "claude"


def test_summary_skips_footer_chrome_and_reports_the_last_real_line():
    result = {
        "status": "idle",
        "tail": ["Fixed the typo and committed.", "shift+tab to cycle", "bypass permissions on"],
    }
    spoken = delegate.summary(result)
    assert "Fixed the typo" in spoken
    assert "shift+tab" not in spoken
    assert "waiting for an approval" in delegate.summary(
        {"status": "permission", "tail": ["Do you want to run this?"]}
    )


def test_wait_settled_returns_as_soon_as_the_session_is_not_running(monkeypatch):
    polls = [{"status": "running", "tail": []}, {"status": "done", "tail": ["ok"]}]
    monkeypatch.setattr(delegate.agents, "poll", lambda session: polls.pop(0))
    result = asyncio.run(delegate.wait_settled("friday-agent-x", interval=0.01))
    assert result["status"] == "done"
