"""Permission tiers for tool execution: an explicit allowlist, default-deny.

Every tool the LLM can call is mapped to exactly one `Risk` tier in `RISK`.
Anything not in that table -- a hallucinated tool name, a renamed tool, a
tool added without a tier -- resolves to `Risk.DESTRUCTIVE`, so an
unrecognised call needs explicit approval rather than being waved through.

Read-only and safe-reversible tiers auto-execute. Machine-modifying and
destructive tiers go to an `ApprovalCallback` the caller supplies, and the
callback is handed the exact action string before anything runs.

Not a policy engine: a dict, a lookup, and one async check.
"""

from __future__ import annotations

import json
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from enum import Enum


class Risk(Enum):
    READ_ONLY = "read_only"
    SAFE_REVERSIBLE = "safe_reversible"
    MACHINE_MODIFYING = "machine_modifying"
    DESTRUCTIVE = "destructive"


# The allowlist. A tool absent from this table is treated as DESTRUCTIVE.
RISK: dict[str, Risk] = {
    "read_file": Risk.READ_ONLY,
    "list_processes": Risk.READ_ONLY,
    "read_log": Risk.READ_ONLY,
    "run_readonly_command": Risk.READ_ONLY,
    # Any command at all, as the user. Runs under FRIDAY_AUTO_APPROVE like the
    # other non-auto tiers, and never after the turn read mail or files.
    "run_command": Risk.DESTRUCTIVE,
    "open_app": Risk.SAFE_REVERSIBLE,
    "install_package": Risk.MACHINE_MODIFYING,
    "delete_path": Risk.DESTRUCTIVE,
    # Coding-agent delegation runs real processes in tmux panes.
    #   - check_agent_status only captures pane text, no side effect.
    #   - delegate_coding_agent spawns a process that can edit the user's files
    #     (reversible via git / killing the session, but not read-only).
    #   - stop_coding_agent kills an in-progress agent, which can discard
    #     uncommitted work the agent was mid-way through.
    "check_agent_status": Risk.READ_ONLY,
    "delegate_coding_agent": Risk.MACHINE_MODIFYING,
    "stop_coding_agent": Risk.DESTRUCTIVE,
    # web_search sends data OUT to a third party (Exa), but the call has no side
    # effect on this machine. The exfiltration risk is handled by `safe_query()`
    # refusing secret-shaped or local-data queries and by taint escalation in
    # `tools.execute`, not by an approval prompt (a voice assistant that
    # confirms every search is useless).
    "web_search": Risk.READ_ONLY,
    # screenshot reads the display and ships it to the model; nothing on the
    # machine changes. Privacy is handled by the tool description (only for
    # questions about the screen) and FRIDAY_SCREENSHOT=0.
    "screenshot": Risk.READ_ONLY,
    "query_forecast": Risk.READ_ONLY,
    # Graph calls use a token limited to Calendars.Read and Mail.Read. Mail
    # previews are untrusted text, so read_outlook_mail is also a taint source.
    "read_outlook_calendar": Risk.READ_ONLY,
    "read_outlook_mail": Risk.READ_ONLY,
    # Memory: writing is local and reversible (the row is retired, not
    # deleted); reading is a plain local query. None of it leaves the machine.
    # `recall_history` only reads the wiki and session index, and is a taint
    # source in `tools.TAINT_SOURCES`.
    "remember": Risk.SAFE_REVERSIBLE,
    "recall": Risk.READ_ONLY,
    "forget": Risk.SAFE_REVERSIBLE,
    "recall_history": Risk.READ_ONLY,
    # Registry lookup; changes nothing.
    "cli_search": Risk.READ_ONLY,
    # Dispatchers for the user's CLIs. `tools.execute` resolves each to the
    # real `cli_<name>` and authorizes that tier (`cli_help` too: many programs
    # run instead of printing help). These only keep the every-spec-has-a-tier
    # invariant, at the cautious end.
    "cli_run": Risk.MACHINE_MODIFYING,
    "cli_help": Risk.MACHINE_MODIFYING,
}

AUTO_EXECUTE = frozenset({Risk.READ_ONLY, Risk.SAFE_REVERSIBLE})

# Tiers where the approval prompt must show the exact action verbatim.
EXPLICIT_APPROVAL = frozenset({Risk.DESTRUCTIVE})


class PermissionDenied(Exception):
    """Raised when a tool call is refused: unapproved, unrecognised, or with
    arguments that failed sanitisation. Never a silent downgrade."""


@dataclass(frozen=True)
class ApprovalRequest:
    """What the user is being asked to approve. `action` is the exact,
    fully-rendered action -- it is what must be shown before anything runs."""

    tool: str
    risk: Risk
    arguments: dict
    action: str
    # True when an exfil sink is called after the turn read local file content
    # or private messages. FRIDAY_AUTO_APPROVE does not cover these.
    escalated: bool = False

    @property
    def requires_explicit_approval(self) -> bool:
        return self.risk in EXPLICIT_APPROVAL


# Supplied by the caller; returns True to allow the call.
ApprovalCallback = Callable[[ApprovalRequest], Awaitable[bool]]


def risk_of(tool: str) -> Risk:
    """Tier for `tool`, defaulting to DESTRUCTIVE for anything unrecognised."""
    return RISK.get(tool, Risk.DESTRUCTIVE)


def render_action(tool: str, arguments: dict) -> str:
    """Human-readable, unambiguous rendering of the call to be shown for
    approval. Sorted keys so the same call always renders identically."""
    args = ", ".join(f"{k}={json.dumps(v)}" for k, v in sorted(arguments.items()))
    return f"{tool}({args})"


async def authorize(
    tool: str,
    arguments: dict,
    approve: ApprovalCallback | None = None,
    *,
    force_approval: bool = False,
) -> ApprovalRequest:
    """Gate one tool call. Returns the ApprovalRequest that was evaluated, or
    raises PermissionDenied. Unknown tools and a missing callback both deny.

    `force_approval` sends an otherwise auto-executing call to `approve`
    anyway (used when the turn has already read local file content)."""
    risk = risk_of(tool)
    request = ApprovalRequest(
        tool=tool,
        risk=risk,
        arguments=dict(arguments),
        action=render_action(tool, arguments),
        escalated=force_approval,
    )
    if tool not in RISK:
        raise PermissionDenied(
            f"unrecognised tool {tool!r}: refused as destructive (default deny)"
        )
    if risk in AUTO_EXECUTE and not force_approval:
        return request
    if approve is None:
        raise PermissionDenied(
            f"{risk.value} tool {tool!r} needs approval but no approval callback "
            f"was supplied; refused: {request.action}"
        )
    if not await approve(request):
        raise PermissionDenied(f"approval refused for: {request.action}")
    return request
