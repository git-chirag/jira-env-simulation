"""Out-of-distribution scenarios used only for evaluation.

Nothing here may feed training, validation, or prompt tuning. Each family moves
one thing away from the training generator so a failure can be attributed, and
``combined`` moves everything at once. Rewards and transition rules are
unchanged: only the starting state and the wording of the observation differ.
"""

from __future__ import annotations

import hashlib
import json
import math
import random
from typing import Any, Callable

from .definitions import TASKS
from .scenarios import ASSIGNEES, TITLE_POOLS, build_task_scenario


# Permanently reserved. Use the dev range when debugging prompts or models.
OOD_SEED_RANGES = {
    "ood_dev": range(90_000, 90_200),
    "ood_test": range(100_000, 100_200),
}

OOD_FAMILIES = (
    "wording",
    "queue_size",
    "dependency_shape",
    "partial_state",
    "priority_conflict",
    "recovery",
    "combined",
)
# These two families reuse training-shaped queues on purpose: what is new is
# the text the model reads, or the off-expert state plus a failure notice.
TEMPLATE_BASED_FAMILIES = ("wording", "recovery")

TRAINING_QUEUE_SIZES = (3, 5, 7)
OOD_QUEUE_SIZES = (2, 4, 6, 9, 12)
DEPENDENCY_SHAPES = ("chain", "diamond", "fan_in", "inverted", "two_chains")

OOD_TITLE_POOLS = {
    "high": [
        "Shoppers see a blank page after adding a gift card",
        "Warehouse scanners rejected at every depot",
        "Password reset emails never arrive",
        "Duplicate charges on annual renewals",
        "Search returns nothing for logged-in users",
        "Certificate expired on the partner gateway",
    ],
    "medium": [
        "Time zone wrong on shift rosters",
        "Bulk import stalls at row 5000",
        "German translation overlaps the sidebar",
        "Courier labels print twice",
        "Loyalty points lag by a day",
        "Screen reader skips the consent form",
    ],
    "low": [
        "Rename the staging bucket",
        "Tidy the glossary page",
        "Swap the placeholder avatar",
        "Delete last year's survey form",
        "Align footer icons",
        "Retire the unused beta flag",
    ],
}
OOD_ASSIGNEES = ["Priyanka R.", "tomasz", "j.okafor", "Lin Wei", "night-shift", "sre-rota"]
OOD_DETAILS = [
    "Reported through the partner forum.",
    "Two screenshots attached.",
    "Mentioned again in the Tuesday call.",
    "Browser version was not recorded.",
    "Also seen on the tablet layout.",
    "Copied from the old tracker.",
]


def ood_seeds(split: str = "ood_test", limit: int | None = None) -> list[int]:
    """Return the reserved seeds for one OOD split."""

    if split not in OOD_SEED_RANGES:
        raise ValueError(f"Unknown OOD split {split!r}; choose from {', '.join(OOD_SEED_RANGES)}")
    seeds = list(OOD_SEED_RANGES[split])
    if limit is not None and not 1 <= limit <= len(seeds):
        raise ValueError(f"limit must be between 1 and {len(seeds)}")
    return seeds if limit is None else seeds[:limit]


def minimum_steps(tickets: list[dict[str, Any]]) -> int:
    """Fewest actions that close the queue: assign, start, and resolve as needed."""

    return sum(
        1 + (ticket["status"] == "open") + (not ticket["assigned_to"])
        for ticket in tickets
        if ticket["status"] != "resolved"
    )


def _step_budget(tickets: list[dict[str, Any]]) -> int:
    """Leave room for about 10% wasted actions, and never fewer than two."""

    needed = minimum_steps(tickets)
    return needed + max(2, math.ceil(0.1 * needed))


def _edges(shape: str, size: int, rng: random.Random) -> dict[int, list[int]]:
    """Return ``{ticket index: blocker indices}``; edges always point backwards."""

    if shape == "chain":
        return {index: [index - 1] for index in range(1, min(size, 4))}
    if shape == "diamond":
        return {1: [0], 2: [0], 3: [1, 2]}
    if shape == "fan_in":
        return {3: [0, 1, 2]}
    if shape == "inverted":
        # A minor ticket gates the urgent one, so priority alone misleads.
        return {1: [0]}
    if shape == "two_chains":
        return {1: [0], 3: [2]} | ({4: [3]} if size > 4 and rng.random() < 0.5 else {})
    raise ValueError(f"Unknown dependency shape: {shape}")


def _priorities(size: int, highs: int, rng: random.Random) -> list[str]:
    rest = [rng.choice(("medium", "medium", "low")) for _ in range(size - highs)]
    return ["high"] * highs + rest


def _ticket(priority: str, status: str, owned: bool) -> dict[str, Any]:
    # ``owned`` is swapped for a real name once the vocabulary is chosen.
    return {"priority": priority, "status": status, "assigned_to": "owner" if owned else None}


def _fresh_tickets(size: int, highs: int, rng: random.Random) -> list[dict[str, Any]]:
    """Mirror training's starting states: urgent work untouched, backlog mixed."""

    tickets = []
    for priority in _priorities(size, highs, rng):
        if priority == "high":
            tickets.append(_ticket(priority, "open", False))
        else:
            tickets.append(_ticket(priority, *rng.choice(
                [("open", False), ("open", False), ("in_progress", True), ("resolved", True)]
            )))
    return tickets


def _scramble_progress(tickets: list[dict[str, Any]], rng: random.Random) -> None:
    """Leave work half done, including states the training rules cannot reach."""

    for ticket in tickets:
        ticket["status"], owned = rng.choice(
            [("open", True), ("open", False), ("in_progress", True), ("in_progress", False),
             ("resolved", True)]
        )
        ticket["assigned_to"] = "owner" if owned else None
    # Work under way that nobody owns: it needs an owner but not another start.
    orphan = rng.choice(tickets)
    orphan.update(status="in_progress", assigned_to=None)


def _finalize(
    tickets: list[dict[str, Any]],
    edges: dict[int, list[int]],
    rng: random.Random,
    *,
    new_vocabulary: bool,
) -> tuple[list[dict[str, Any]], dict[int, list[int]]]:
    """Attach IDs, titles, and owners, then shuffle independently of priority."""

    pools = OOD_TITLE_POOLS if new_vocabulary else TITLE_POOLS
    owners = OOD_ASSIGNEES if new_vocabulary else ASSIGNEES
    ids = rng.sample(range(1000, 10_000) if new_vocabulary else range(100, 1000), len(tickets))
    unused = {priority: rng.sample(titles, len(titles)) for priority, titles in pools.items()}
    for ticket, ticket_id in zip(tickets, ids):
        priority = ticket["priority"]
        if not unused[priority]:
            unused[priority] = rng.sample(pools[priority], len(pools[priority]))
        ticket["id"] = ticket_id
        ticket["title"] = unused[priority].pop()
        if ticket["assigned_to"]:
            ticket["assigned_to"] = rng.choice(owners)
        if new_vocabulary:
            ticket["detail"] = rng.choice(OOD_DETAILS)
    dependencies = {ids[index]: [ids[blocker] for blocker in blockers]
                    for index, blockers in edges.items()}
    rng.shuffle(tickets)
    return tickets, dependencies


def _is_blocked(ticket_id: int, tickets: list[dict[str, Any]], dependencies: dict[int, list[int]]) -> bool:
    status = {ticket["id"]: ticket["status"] for ticket in tickets}
    return any(status[blocker] != "resolved" for blocker in dependencies.get(ticket_id, []))


def _advance_off_expert(
    tickets: list[dict[str, Any]], dependencies: dict[int, list[int]], rng: random.Random
) -> None:
    """Make some legal progress in random order, as an imperfect agent would."""

    for _ in range(rng.randint(1, max(1, minimum_steps(tickets) // 2))):
        choices = [
            ticket for ticket in tickets
            if ticket["status"] != "resolved"
            and (not ticket["assigned_to"] or not _is_blocked(ticket["id"], tickets, dependencies))
        ]
        ticket = rng.choice(choices)
        if not ticket["assigned_to"]:
            ticket["assigned_to"] = "agent"
        elif ticket["status"] == "open":
            ticket["status"] = "in_progress"
        else:
            ticket["status"] = "resolved"


def _failed_action(
    tickets: list[dict[str, Any]], dependencies: dict[int, list[int]], rng: random.Random
) -> dict[str, Any]:
    """Pick an action the environment will reject in this exact state."""

    options = []
    for ticket in tickets:
        if ticket["status"] == "resolved":
            continue
        blocked = _is_blocked(ticket["id"], tickets, dependencies)
        if blocked or not ticket["assigned_to"] or ticket["status"] != "in_progress":
            options.append({"action": "resolve_ticket", "ticket_id": ticket["id"]})
        if blocked or not ticket["assigned_to"]:
            options.append({"action": "start_work", "ticket_id": ticket["id"]})
        if ticket["assigned_to"]:
            options.append(
                {"action": "assign_ticket", "ticket_id": ticket["id"], "assignee": "agent"}
            )
    return rng.choice(options)


def build_ood_scenario(family: str, seed: int) -> dict[str, Any]:
    """Create one reproducible, solvable evaluation scenario."""

    if family not in OOD_FAMILIES:
        raise KeyError(f"Unknown OOD family: {family}")
    rng = random.Random(f"ood:{family}:{seed}")
    renderer = "canonical"
    failed_action = None
    shape = "none"

    if family in TEMPLATE_BASED_FAMILIES:
        base, _ = build_task_scenario(rng.choice(tuple(TASKS)), seed)
        index = {ticket["id"]: position for position, ticket in enumerate(base["initial_tickets"])}
        edges = {
            index[ticket_id]: [index[blocker] for blocker in blockers]
            for ticket_id, blockers in base["dependencies"].items()
        }
        tickets = [
            _ticket(ticket["priority"], ticket["status"], bool(ticket["assigned_to"]))
            for ticket in base["initial_tickets"]
        ]
        shape = "training" if edges else "none"
    elif family == "queue_size":
        size = rng.choice(OOD_QUEUE_SIZES)
        tickets, edges = _fresh_tickets(size, 1, rng), {}
    elif family == "dependency_shape":
        shape = rng.choice(DEPENDENCY_SHAPES)
        size = rng.choice((5, 7))
        tickets, edges = _fresh_tickets(size, 1, rng), _edges(shape, size, rng)
    elif family == "partial_state":
        tickets, edges = _fresh_tickets(rng.choice((5, 7)), 1, rng), {}
        _scramble_progress(tickets, rng)
    elif family == "priority_conflict":
        # Several urgent tickets at once. They cannot all meet the three-step
        # SLA, so the policy has to keep order while some work runs late.
        size = rng.choice((5, 7))
        tickets, edges = _fresh_tickets(size, rng.randint(2, 4), rng), {}
    else:
        size = rng.choice((6, 9, 12))
        shape = rng.choice(DEPENDENCY_SHAPES)
        tickets, edges = _fresh_tickets(size, rng.randint(2, 3), rng), _edges(shape, size, rng)
        _scramble_progress(tickets, rng)

    if family in {"dependency_shape", "combined"}:
        # Every ticket in the graph starts unresolved so the shape matters, and
        # priorities are dealt independently of position in the graph.
        rng.shuffle(tickets)
        if shape == "inverted":
            tickets.sort(key=lambda ticket: ticket["priority"] == "high", reverse=True)
            tickets[0], tickets[1] = tickets[1], tickets[0]
            tickets[0]["priority"] = "low"
        for position in set(edges) | {blocker for blockers in edges.values() for blocker in blockers}:
            if tickets[position]["status"] == "resolved":
                tickets[position].update(status="open", assigned_to=None)

    new_vocabulary = family in {"wording", "combined"}
    if new_vocabulary:
        renderer = rng.choice(OOD_RENDERERS)
    tickets, dependencies = _finalize(tickets, edges, rng, new_vocabulary=new_vocabulary)
    if family == "recovery":
        _advance_off_expert(tickets, dependencies, rng)
    if family == "recovery" or (family == "combined" and rng.random() < 0.5):
        failed_action = _failed_action(tickets, dependencies, rng)

    # The tier only selects an existing reward function and objective sentence.
    tier = "hard" if dependencies or len(tickets) > 5 else "medium" if len(tickets) > 3 else "easy"
    budget = _step_budget(tickets) + (failed_action is not None)
    return {
        "family": family,
        "task_id": tier,
        "description": TASKS[tier]["description"],
        "scenario_seed": seed,
        "renderer": renderer,
        "dependency_shape": shape,
        "queue_size": len(tickets),
        "minimum_steps": minimum_steps(tickets),
        "initial_tickets": tickets,
        "dependencies": dependencies,
        "failed_action": failed_action,
        "steps": [{"milestone": "work the queue"}] * budget,
    }


def suite_fingerprint(split: str = "ood_test") -> str:
    """Hash every scenario so a silent change to the frozen suite is visible."""

    digest = hashlib.sha256()
    for family in OOD_FAMILIES:
        for seed in ood_seeds(split):
            digest.update(json.dumps(build_ood_scenario(family, seed), sort_keys=True).encode())
    return digest.hexdigest()


# --- Observation wording -----------------------------------------------------
# Every renderer states the same facts as the neutral observation: ID, title,
# priority, status, owner, and all blockers. None recommends a ticket or a move.

_ACTIONS = "assign_ticket, start_work, resolve_ticket, change_priority, add_comment"


def _refs(ids: list[int]) -> str:
    return ", ".join(f"#{ticket_id}" for ticket_id in ids)


def _render_prose(tickets: list[dict[str, Any]], used: int, budget: int) -> str:
    urgency = {"high": "high urgency", "medium": "medium urgency", "low": "low urgency"}
    progress = {"open": "nobody has begun it", "in_progress": "it is being worked on",
                "resolved": "it is finished"}
    lines = [f"Here is where the team's board stands after {used} of {budget} moves.", ""]
    for ticket in tickets:
        owner = f"{ticket['assigned_to']} owns it" if ticket["assigned_to"] else "it has no owner"
        waits = f" It cannot be worked on until {_refs(ticket['blockers'])} is finished." if ticket["blockers"] else ""
        lines.append(
            f"#{ticket['id']} \"{ticket['title']}\" is {urgency[ticket['priority']]}; {owner} and "
            f"{progress[ticket['status']]}.{waits} {ticket['detail']}"
        )
    lines += ["", "The goal is to get every item finished, most urgent first.",
              f"Moves you can make: {_ACTIONS}."]
    return "\n".join(lines)


def _render_table(tickets: list[dict[str, Any]], used: int, budget: int) -> str:
    level = {"high": "P1", "medium": "P2", "low": "P3"}
    state = {"open": "To do", "in_progress": "Doing", "resolved": "Done"}
    lines = [
        f"BOARD EXPORT | moves used {used}/{budget}",
        "P1 = high, P2 = medium, P3 = low",
        "",
        "| Key | Level | State | Owner | Waiting on | Summary | Notes |",
        "|---|---|---|---|---|---|---|",
    ]
    lines += [
        f"| {ticket['id']} | {level[ticket['priority']]} | {state[ticket['status']]} | "
        f"{ticket['assigned_to'] or '-'} | {_refs(ticket['blockers']) or '-'} | "
        f"{ticket['title']} | {ticket['detail']} |"
        for ticket in tickets
    ]
    lines += ["", "Aim: every row Done, higher levels first.", f"Operations: {_ACTIONS}."]
    return "\n".join(lines)


def _render_json(tickets: list[dict[str, Any]], used: int, budget: int) -> str:
    state = {"open": "backlog", "in_progress": "active", "resolved": "closed"}
    payload = {
        "moves_used": used,
        "moves_allowed": budget,
        "goal": "close every issue, highest severity first",
        "operations": _ACTIONS.split(", "),
        "issues": [
            {
                "number": ticket["id"],
                "summary": ticket["title"],
                "severity": ticket["priority"],
                "stage": state[ticket["status"]],
                "owner": ticket["assigned_to"],
                "depends_on": ticket["blockers"],
                "note": ticket["detail"],
            }
            for ticket in tickets
        ],
    }
    return json.dumps(payload, indent=1)


def _render_digest(tickets: list[dict[str, Any]], used: int, budget: int) -> str:
    lines = [f"Shift handover, move {used + 1} of {budget}. Everything below should end up closed, "
             "with the more severe items handled ahead of the rest."]
    for status, heading in (("resolved", "CLOSED"), ("in_progress", "UNDER WAY"), ("open", "NOT STARTED")):
        lines += ["", heading]
        section = [ticket for ticket in tickets if ticket["status"] == status]
        for ticket in section:
            lines.append(f"- [{ticket['id']}] {ticket['title']} (severity {ticket['priority']})")
            lines.append(
                f"  with: {ticket['assigned_to'] or 'unclaimed'} / held up by: "
                f"{_refs(ticket['blockers']) or 'nothing'} / {ticket['detail']}"
            )
        if not section:
            lines.append("- (none)")
    lines += ["", f"Allowed operations: {_ACTIONS}."]
    return "\n".join(lines)


_RENDERERS: dict[str, Callable[[list[dict[str, Any]], int, int], str]] = {
    "prose": _render_prose,
    "table": _render_table,
    "json": _render_json,
    "digest": _render_digest,
}
OOD_RENDERERS = tuple(_RENDERERS)


def render_observation(renderer: str, tickets: list[dict[str, Any]], used: int, budget: int) -> str:
    """Describe the live state with one of the unseen observation styles."""

    return _RENDERERS[renderer](tickets, used, budget)
