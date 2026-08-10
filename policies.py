"""Agent policies shared by inference, data collection, and evaluation.

A policy maps the current textual observation and short history to one decision.
It does not mutate the environment. Keeping this boundary small lets hosted,
rule-based, random, and later locally-trained policies use the same rollouts.
"""

from __future__ import annotations

import json
import random
import re
import textwrap
from dataclasses import dataclass
from typing import Any, Protocol, Sequence

from openai import OpenAI


ACTION_NAMES = (
    "assign_ticket",
    "start_work",
    "resolve_ticket",
    "change_priority",
    "add_comment",
)
SYSTEM_PROMPT = textwrap.dedent(
    """
    You are a disciplined Jira workflow assistant.
    Inspect the current queue and choose the single best next workflow action.
    Respect ownership, active-work, priority, SLA, and dependency constraints.

    Reply with exactly one JSON object containing action and ticket_id.
    Include assignee for assign_ticket, priority and reason for change_priority,
    and comment for add_comment. Do not include markdown or explanation.
    """
).strip()

FOCUS_PATTERN = re.compile(r"(?:Recommended|Current) focus:\s*Ticket #(\d+)", re.IGNORECASE)
TICKET_PATTERN = re.compile(r"Ticket #(\d+)", re.IGNORECASE)
PRIORITY_RANK = {"high": 0, "medium": 1, "low": 2}


@dataclass(frozen=True)
class PolicyDecision:
    """A policy result. Invalid model output remains invalid for honest scoring."""

    action: dict[str, Any] | None
    raw_response: str | None = None
    error: str | None = None
    used_fallback: bool = False

    @property
    def valid(self) -> bool:
        return self.action is not None


class Policy(Protocol):
    """Structural interface implemented by every policy used in a rollout."""

    name: str

    def decide(self, observation: str, history: Sequence[dict[str, Any]]) -> PolicyDecision:
        ...


def normalize_action(text: str) -> dict[str, Any] | None:
    """Parse strict model JSON and enforce action-specific required fields."""

    candidate = (text or "").strip()
    if candidate.startswith("```"):
        candidate = re.sub(r"^```(?:json)?\s*|\s*```$", "", candidate, flags=re.IGNORECASE)
    try:
        payload = json.loads(candidate)
    except (json.JSONDecodeError, TypeError):
        return None
    if not isinstance(payload, dict):
        return None

    action_name = str(payload.get("action", "")).strip().lower()
    ticket_id = payload.get("ticket_id")
    if action_name not in ACTION_NAMES or not isinstance(ticket_id, int) or isinstance(ticket_id, bool):
        return None

    normalized: dict[str, Any] = {"action": action_name, "ticket_id": ticket_id}
    for field in ("assignee", "priority", "comment", "reason"):
        value = payload.get(field)
        if isinstance(value, str) and value.strip():
            normalized[field] = value.strip()
    if normalized.get("priority", "").lower() not in {"", "low", "medium", "high"}:
        return None

    required = {
        "assign_ticket": ("assignee",),
        "change_priority": ("priority", "reason"),
        "add_comment": ("comment",),
    }.get(action_name, ())
    if any(not normalized.get(field) for field in required):
        return None
    return normalized


def extract_ticket_ids(observation: str) -> list[int]:
    """Find visible ticket identifiers without depending on private env state."""

    return sorted({int(match) for match in TICKET_PATTERN.findall(observation or "")})


def focus_ticket_id(observation: str) -> int | None:
    """Read the environment's recommended ticket from the textual observation."""

    match = FOCUS_PATTERN.search(observation or "")
    return int(match.group(1)) if match else None


def build_action_payload(action_name: str, ticket_id: int) -> dict[str, Any]:
    """Fill safe defaults for baselines that select only action name and target."""

    payload: dict[str, Any] = {"action": action_name, "ticket_id": ticket_id}
    if action_name == "assign_ticket":
        payload["assignee"] = "agent"
    elif action_name == "change_priority":
        payload.update(priority="high", reason="Escalated because the ticket is approaching SLA risk.")
    elif action_name == "add_comment":
        payload["comment"] = "Documenting the current blocker and operational risk."
    return payload


def _neutral_ticket_states(observation: str) -> dict[int, dict[str, Any]]:
    """Parse the machine-regular neutral observation without using hidden hints."""

    tickets: dict[int, dict[str, Any]] = {}
    for line in (observation or "").splitlines():
        match = re.match(r"Ticket #(\d+):\s*(.*)", line.strip(), flags=re.IGNORECASE)
        if not match:
            continue
        fields: dict[str, str] = {}
        for segment in match.group(2).rstrip(".").split("; "):
            if "=" in segment:
                key, value = segment.split("=", 1)
                fields[key.strip().lower()] = value.strip().strip("'").lower()
        if not {"priority", "status", "assignee", "blocked_by"}.issubset(fields):
            continue
        blocked_by = [
            int(value)
            for value in fields["blocked_by"].split(",")
            if value.strip().isdigit()
        ]
        tickets[int(match.group(1))] = {
            **fields,
            "blocked_by": blocked_by,
        }
    return tickets


def _neutral_rule_action(observation: str) -> dict[str, Any] | None:
    """Choose a productive action from visible neutral-state facts only."""

    tickets = _neutral_ticket_states(observation)
    unresolved = [
        (ticket_id, ticket)
        for ticket_id, ticket in tickets.items()
        if ticket["status"] != "resolved"
    ]
    if not unresolved:
        return None

    def blocked(ticket: dict[str, Any]) -> bool:
        return any(
            tickets.get(dependency_id, {}).get("status") != "resolved"
            for dependency_id in ticket["blocked_by"]
        )

    ready = [(ticket_id, ticket) for ticket_id, ticket in unresolved if not blocked(ticket)]
    candidates = ready or unresolved
    ticket_id, ticket = min(
        candidates,
        key=lambda item: (PRIORITY_RANK.get(item[1]["priority"], 3), item[0]),
    )
    if ticket["assignee"] == "none":
        action_name = "assign_ticket"
    elif ticket["status"] == "open" and not blocked(ticket):
        action_name = "start_work"
    elif ticket["status"] == "in_progress" and not blocked(ticket):
        action_name = "resolve_ticket"
    else:
        return None
    return build_action_payload(action_name, ticket_id)


def choose_rule_based_action(observation: str) -> dict[str, Any]:
    """Implement the expert's assign -> start -> resolve workflow discipline."""

    neutral_action = _neutral_rule_action(observation)
    if neutral_action is not None:
        return neutral_action

    focus_id = focus_ticket_id(observation)
    visible_ids = extract_ticket_ids(observation)
    ticket_id = focus_id or (visible_ids[0] if visible_ids else 1)
    focus_line = next(
        (line.lower() for line in observation.splitlines() if line.lower().startswith(f"ticket #{ticket_id} ")),
        "",
    )
    if "currently unassigned" in focus_line:
        action_name = "assign_ticket"
    elif "needs active work" in focus_line and "blocked until" not in focus_line:
        action_name = "start_work"
    elif "ready to resolve" in focus_line and "blocked until" not in focus_line:
        action_name = "resolve_ticket"
    elif "blocked until" in focus_line:
        action_name = "add_comment"
    else:
        action_name = "assign_ticket"
    return build_action_payload(action_name, ticket_id)


def action_is_plausible(action: dict[str, Any], observation: str) -> bool:
    """Conservative safety check used only by the guarded demonstration policy."""

    neutral_states = _neutral_ticket_states(observation)
    if neutral_states:
        ticket = neutral_states.get(action["ticket_id"])
        if not ticket or ticket["status"] == "resolved":
            return False
        is_blocked = any(
            neutral_states.get(dependency_id, {}).get("status") != "resolved"
            for dependency_id in ticket["blocked_by"]
        )
        if action["action"] == "assign_ticket":
            return ticket["assignee"] == "none"
        if action["action"] == "start_work":
            return ticket["status"] == "open" and ticket["assignee"] != "none" and not is_blocked
        if action["action"] == "resolve_ticket":
            return (
                ticket["status"] == "in_progress"
                and ticket["assignee"] != "none"
                and not is_blocked
            )
        return action["action"] in {"change_priority", "add_comment"}

    ticket_id = action["ticket_id"]
    line = next(
        (line.lower() for line in observation.splitlines() if line.lower().startswith(f"ticket #{ticket_id} ")),
        "",
    )
    if not line or "already resolved" in line:
        return False
    name = action["action"]
    if name == "assign_ticket":
        return "currently unassigned" in line
    if name == "start_work":
        return "needs active work" in line and "blocked until" not in line
    if name == "resolve_ticket":
        return "ready to resolve" in line and "blocked until" not in line
    return name in {"change_priority", "add_comment"}


class RuleBasedPolicy:
    """Deterministic expert used for demonstrations and an upper-bound baseline."""

    name = "rule"

    def decide(self, observation: str, history: Sequence[dict[str, Any]]) -> PolicyDecision:
        del history
        return PolicyDecision(action=choose_rule_based_action(observation))


class RandomPolicy:
    """Schema-valid but behaviorally random lower-bound policy."""

    name = "random"

    def __init__(self, seed: int = 42) -> None:
        self._rng = random.Random(seed)

    def decide(self, observation: str, history: Sequence[dict[str, Any]]) -> PolicyDecision:
        del history
        ids = extract_ticket_ids(observation)
        ticket_id = self._rng.choice(ids) if ids else 1
        return PolicyDecision(action=build_action_payload(self._rng.choice(ACTION_NAMES), ticket_id))


class HostedLLMPolicy:
    """Raw hosted-model policy: malformed or implausible output is never corrected."""

    name = "raw_llm"

    def __init__(self, client: OpenAI, model: str, temperature: float = 0.0, max_tokens: int = 128) -> None:
        self.client = client
        self.model = model
        self.temperature = temperature
        self.max_tokens = max_tokens

    def decide(self, observation: str, history: Sequence[dict[str, Any]]) -> PolicyDecision:
        """Ask an OpenAI-compatible endpoint for one uncorrected JSON action."""

        recent = json.dumps(list(history[-3:]), separators=(",", ":")) if history else "[]"
        prompt = f"Current Jira observation:\n{observation}\n\nRecent decisions:\n{recent}\n\nYour decision:"
        try:
            completion = self.client.chat.completions.create(
                model=self.model,
                messages=[
                    {"role": "system", "content": SYSTEM_PROMPT},
                    {"role": "user", "content": prompt},
                ],
                temperature=self.temperature,
                max_tokens=self.max_tokens,
                stream=False,
            )
            raw = completion.choices[0].message.content or ""
            action = normalize_action(raw)
            if action is None:
                return PolicyDecision(None, raw_response=raw, error="invalid_action_schema")
            if action["ticket_id"] not in extract_ticket_ids(observation):
                return PolicyDecision(None, raw_response=raw, error="unknown_ticket")
            return PolicyDecision(action, raw_response=raw)
        except Exception as exc:
            return PolicyDecision(None, error=f"model_error:{type(exc).__name__}")


class GuardedLLMPolicy:
    """Demo policy that preserves the old fallback behavior; do not use for model evaluation."""

    name = "safe_llm"

    def __init__(self, model_policy: HostedLLMPolicy) -> None:
        self.model_policy = model_policy
        self.fallback = RuleBasedPolicy()

    def decide(self, observation: str, history: Sequence[dict[str, Any]]) -> PolicyDecision:
        """Use the expert only when the hosted model cannot produce a safe action."""

        decision = self.model_policy.decide(observation, history)
        if decision.action is not None and action_is_plausible(decision.action, observation):
            return decision
        fallback = self.fallback.decide(observation, history)
        return PolicyDecision(
            fallback.action,
            raw_response=decision.raw_response,
            error=decision.error or "implausible_action",
            used_fallback=True,
        )
