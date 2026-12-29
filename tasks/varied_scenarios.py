"""Varied starting queues and observation wording for training and validation.

The original templates give every journey of one difficulty the same length,
queue size, and dependency shape. This module draws those freely instead. Rules
and rewards are untouched: only starting states and wording differ.

It must stay clear of the frozen test suite in ``tasks.ood_scenarios``. Seeds,
titles, owners, notes, formats, and dependency shapes are all separate, and
queue sizes the suite calls new are never generated here.
"""

from __future__ import annotations

import random
from typing import Any, Callable

from .definitions import TASKS


VARIED_SEED_RANGES = {
    "train": range(10_000, 30_000),
    "validation": range(30_000, 34_000),
}

# The test suite measures sizes 2, 4, 6, 9 and 12, so those stay unseen.
QUEUE_SIZES = (3, 5, 7, 8, 10, 11)
START_PROFILES = ("untouched", "claimed", "underway", "unowned_work", "nearly_done", "mixed")
DEPENDENCY_FAMILIES = ("none", "tree", "converging", "long_chain", "scattered", "layered")
# Validation also uses one format and one graph family that training never sees,
# so choosing a checkpoint does not only reward memorizing the training formats.
HELD_OUT_STYLE = "ledger"
# Some journeys stress one situation that plain random draws rarely produce.
EMPHASES = ("none", "none", "several_urgent", "unowned_work", "urgent_behind_minor")
HELD_OUT_DEPENDENCIES = "layered"

SUBJECTS = [
    "Invoice PDF", "Calendar sync", "Tax calculation", "Chat widget", "Stock counter",
    "Push notification", "Audit trail", "Address lookup", "Data warehouse load", "Coupon engine",
    "Video upload", "Two-factor prompt", "Subscription renewal", "Map view", "Payroll feed",
    "Survey builder", "Backup job", "Image resizer", "Referral link", "Driver app",
    "Seat picker", "Contract signing", "Email digest", "Permissions page", "Currency converter",
]
PROBLEMS = [
    "times out", "shows stale values", "rejects valid input", "drops the last record",
    "is slow after the upgrade", "needs a config change", "fails on retry", "ignores filters",
    "loses unsaved edits", "returns the wrong region", "needs a copy edit", "logs too much",
    "breaks in dark mode", "is missing a label", "sends two copies", "needs an owner guide",
]
OWNERS = ["farah", "Mateo", "k.nguyen", "Ingrid S.", "yusuf", "platform-team", "Chloe", "b.adeyemi"]
NOTES = [
    "Seen twice this month.", "Logs are in the shared folder.", "Finance asked about it.",
    "Reproduced on a test account.", "Linked to an older report.", "Reporter is on leave.",
    "Affects the mobile build as well.", "Vendor has been told.",
]
OBJECTIVES = [
    "Work through every unresolved ticket, taking the highest priority available work first.",
    "Clear the whole queue in priority order without touching blocked tickets.",
    "Bring all tickets to resolution; urgent available work comes before the rest.",
]


def split_for_seed(seed: int) -> str:
    for split, seeds in VARIED_SEED_RANGES.items():
        if seed in seeds:
            return split
    raise ValueError(f"Seed {seed} is not reserved for varied journeys")


def varied_seeds(split: str) -> range:
    if split not in VARIED_SEED_RANGES:
        raise ValueError(f"Unknown varied split {split!r}")
    return VARIED_SEED_RANGES[split]


def minimum_steps(tickets: list[dict[str, Any]]) -> int:
    """Fewest actions that close the queue: assign, start, and resolve as needed."""

    return sum(
        1 + (ticket["status"] == "open") + (not ticket["assigned_to"])
        for ticket in tickets
        if ticket["status"] != "resolved"
    )


# --- Dependency graphs -------------------------------------------------------

def graph_shape(edges: dict[int, list[int]]) -> str:
    """Name-free shape of a dependency graph, equal for relabelled graphs.

    Uses the same neighbour-folding idea as ``training.ood_overlap``. Graphs it
    cannot tell apart are treated as equal, which only rejects more of them.
    """

    nodes = set(edges) | {blocker for blockers in edges.values() for blocker in blockers}
    label = {node: "" for node in nodes}
    for _ in nodes:
        # Labels stay short because each round replaces them with their rank.
        full = {
            node: (
                label[node],
                tuple(sorted(label[blocker] for blocker in edges.get(node, []))),
                tuple(sorted(label[other] for other in nodes if node in edges.get(other, []))),
            )
            for node in nodes
        }
        rank = {value: f"{index:02d}" for index, value in enumerate(sorted(set(full.values())))}
        label = {node: rank[full[node]] for node in nodes}
    arrows = sorted(f"{label[blocker]}>{label[node]}" for node in edges for blocker in edges[node])
    return f"{len(nodes)}:{','.join(arrows)}" if arrows else "none"


# Every graph the test suite can build: a single link, chains of three and four,
# a diamond, three-into-one, and two separate chains.
RESERVED_SHAPES = frozenset(
    graph_shape(edges)
    for edges in (
        {1: [0]},
        {1: [0], 2: [1]},
        {1: [0], 2: [1], 3: [2]},
        {1: [0], 2: [0], 3: [1, 2]},
        {3: [0, 1, 2]},
        {1: [0], 3: [2]},
        {1: [0], 3: [2], 4: [3]},
    )
)


def _propose_edges(family: str, size: int, rng: random.Random) -> dict[int, list[int]]:
    """Return ``{ticket index: blocker indices}``; edges always point backwards."""

    if family == "tree":
        nodes = rng.randint(3, min(size, 7))
        return {node: [rng.randrange(node)] for node in range(1, nodes)}
    if family == "converging":
        nodes = rng.randint(3, min(size, 7))
        edges: dict[int, list[int]] = {}
        for node in range(nodes - 1):
            edges.setdefault(rng.randrange(node + 1, nodes), []).append(node)
        return edges
    if family == "long_chain":
        return {node: [node - 1] for node in range(1, min(size, rng.randint(5, 7)))}
    if family == "scattered":
        return {
            node: sorted(rng.sample(range(node), rng.choice((1, 1, 2)) if node > 1 else 1))
            for node in range(1, size)
            if rng.random() < 0.45
        }
    if family == "layered":
        split = rng.randint(2, max(2, min(size, 7) - 2))
        return {
            node: sorted(rng.sample(range(split), rng.randint(1, min(2, split))))
            for node in range(split, min(size, 7))
        }
    raise ValueError(f"Unknown dependency family: {family}")


def _edges(family: str, size: int, rng: random.Random) -> dict[int, list[int]]:
    if family == "none":
        return {}
    while True:
        edges = _propose_edges(family, size, rng)
        if edges and graph_shape(edges) not in RESERVED_SHAPES:
            return edges


# --- Starting queues ---------------------------------------------------------

_STARTS = {
    "untouched": [("open", False)],
    "claimed": [("open", True), ("open", True), ("open", False)],
    "underway": [("in_progress", True), ("in_progress", True), ("open", True), ("open", False)],
    "unowned_work": [("in_progress", False), ("open", False), ("in_progress", True)],
    "nearly_done": [("resolved", True)] * 5 + [("open", False), ("in_progress", True), ("open", True)],
    "mixed": [("open", False), ("open", True), ("in_progress", True), ("in_progress", False),
              ("resolved", True)],
}


def _apply_emphasis(
    emphasis: str, tickets: list[dict[str, Any]], edges: dict[int, list[int]], rng: random.Random
) -> None:
    if emphasis == "several_urgent":
        for ticket in rng.sample(tickets, rng.randint(2, min(5, len(tickets)))):
            ticket["priority"] = "high"
            if ticket["status"] == "resolved":
                ticket.update(status="open", assigned_to=None)
    elif emphasis == "unowned_work":
        for ticket in rng.sample(tickets, rng.randint(2, 3)):
            ticket.update(status="in_progress", assigned_to=None)
    elif emphasis == "urgent_behind_minor" and edges:
        node = rng.choice(sorted(edges))
        tickets[node]["priority"] = "high"
        for index in (node, *edges[node]):
            if index != node:
                tickets[index]["priority"] = rng.choice(("medium", "low"))
            if tickets[index]["status"] == "resolved":
                tickets[index].update(status="open")


def _ticket_ids(size: int, rng: random.Random) -> list[int]:
    """Draw three, four, or five digit IDs so length carries no meaning."""

    ids: set[int] = set()
    while len(ids) < size:
        digits = rng.choice((3, 4, 5))
        ids.add(rng.randrange(10 ** (digits - 1), 10**digits))
    shuffled = sorted(ids)
    rng.shuffle(shuffled)
    return shuffled


def build_varied_scenario(seed: int) -> dict[str, Any]:
    """Create one reproducible, solvable starting queue; the seed fixes its split."""

    split = split_for_seed(seed)
    rng = random.Random(f"varied:{seed}")
    size = rng.choice(QUEUE_SIZES)
    held_out = split == "validation"
    families = [name for name in DEPENDENCY_FAMILIES if held_out or name != HELD_OUT_DEPENDENCIES]
    # Three-ticket queues are too small for the larger graph families.
    families = [name for name in families if size >= 5 or name in {"none", "tree", "converging"}]
    family = rng.choice(families)
    edges = _edges(family, size, rng)
    profile = rng.choice(START_PROFILES)

    # Every mix of priorities can occur, including no urgent work at all.
    weights = rng.choice(((1, 1, 1), (3, 1, 1), (0, 1, 1), (1, 3, 1), (1, 1, 3)))
    tickets = []
    for index in range(size):
        status, owned = rng.choice(_STARTS[profile])
        tickets.append(
            {
                "priority": rng.choices(("high", "medium", "low"), weights)[0],
                "status": status,
                "assigned_to": rng.choice(OWNERS) if owned else None,
            }
        )
    emphasis = rng.choice(EMPHASES)
    _apply_emphasis(emphasis, tickets, edges, rng)
    # A closed ticket cannot depend on an open one. Started work can: the original
    # hard template has it too, and the policy must leave such tickets alone.
    for index in sorted(edges):
        if tickets[index]["status"] == "resolved" and any(
            tickets[blocker]["status"] != "resolved" for blocker in edges[index]
        ):
            tickets[index]["status"] = "open"
    if minimum_steps(tickets) < 3:
        # Too little left to be a journey. Reopening the last ticket is always
        # legal because edges point backwards, so nothing depends on it.
        tickets[-1].update(status="open", assigned_to=None)

    # Titles are independent of priority, so the priority field must be read.
    titles = rng.sample([f"{subject} {problem}" for subject in SUBJECTS for problem in PROBLEMS], size)
    ids = _ticket_ids(size, rng)
    for ticket, ticket_id, title in zip(tickets, ids, titles):
        ticket.update(id=ticket_id, title=title, detail=rng.choice(NOTES))
    dependencies = {ids[node]: [ids[blocker] for blocker in blockers] for node, blockers in edges.items()}
    rng.shuffle(tickets)

    tier = "hard" if dependencies or size >= 7 else "medium" if size > 3 else "easy"
    styles = [name for name in STYLES if held_out or name != HELD_OUT_STYLE]
    return {
        "task_id": tier,
        "description": rng.choice([TASKS[tier]["description"], *OBJECTIVES]),
        "scenario_seed": seed,
        # Many journeys keep the project's own format, which is what the API sends.
        "style": "canonical" if rng.random() < 0.35 else rng.choice([*styles, "freeform", "freeform"]),
        "words": rng.randrange(len(_WORDS)),
        "layout": rng.randrange(1_000_000),
        "emphasis": emphasis,
        "show_notes": rng.random() < 0.5,
        "start_profile": profile,
        "dependency_family": family,
        "dependency_shape": graph_shape(edges),
        "queue_size": size,
        "minimum_steps": minimum_steps(tickets),
        "initial_tickets": tickets,
        "dependencies": dependencies,
    }


# --- Observation wording -----------------------------------------------------
# Each style states every fact of the neutral observation: ID, title, priority,
# status, owner, and all blockers. None recommends a ticket or a move.

_WORDS: tuple[dict[str, str], ...] = (
    {"high": "high", "medium": "medium", "low": "low",
     "open": "open", "in_progress": "in_progress", "resolved": "resolved", "nobody": "none"},
    {"high": "urgent", "medium": "normal", "low": "minor",
     "open": "waiting", "in_progress": "started", "resolved": "complete", "nobody": "unassigned"},
    {"high": "critical", "medium": "standard", "low": "trivial",
     "open": "new", "in_progress": "ongoing", "resolved": "solved", "nobody": "nobody"},
)
_MENU = "add_comment, assign_ticket, change_priority, resolve_ticket, start_work"


def _join(ids: list[int]) -> str:
    return " and ".join(str(ticket_id) for ticket_id in ids)


def _scale(words: dict[str, str]) -> str:
    return f"{words['high']} > {words['medium']} > {words['low']}"


def _render_fields(view: dict[str, Any], words: dict[str, str]) -> str:
    lines = [f"QUEUE (turn {view['turn']}, limit {view['limit']})", view["objective"],
             f"Importance scale: {_scale(words)}"]
    for ticket in view["tickets"]:
        lines += ["", f"ticket: {ticket['id']}", f"  about: {ticket['title']}",
                  f"  importance: {words[ticket['priority']]}",
                  f"  progress: {words[ticket['status']]}",
                  f"  handled by: {ticket['assigned_to'] or words['nobody']}",
                  f"  comes after: {_join(ticket['blockers']) or '-'}"]
        if ticket["detail"]:
            lines.append(f"  remark: {ticket['detail']}")
    return "\n".join([*lines, "", f"You may use {_MENU}."])


def _render_tags(view: dict[str, Any], words: dict[str, str]) -> str:
    lines = [f'<queue turn="{view["turn"]}" limit="{view["limit"]}" scale="{_scale(words).replace(" > ", ",")}">',
             f"  <objective>{view['objective']}</objective>"]
    for ticket in view["tickets"]:
        after = " ".join(str(ticket_id) for ticket_id in ticket["blockers"])
        note = f" <!-- {ticket['detail']} -->" if ticket["detail"] else ""
        lines.append(
            f'  <ticket id="{ticket["id"]}" priority="{words[ticket["priority"]]}" '
            f'status="{words[ticket["status"]]}" assignee="{ticket["assigned_to"] or words["nobody"]}" '
            f'after="{after}">{ticket["title"]}</ticket>{note}'
        )
    return "\n".join([*lines, f"  <commands>{_MENU}</commands>", "</queue>"])


def _render_brief(view: dict[str, Any], words: dict[str, str]) -> str:
    lines = [f"Turn {view['turn']} (limit {view['limit']}). {view['objective']}",
             f"Line layout: id [priority|status|assignee] title <- prerequisites. Order: {_scale(words)}."]
    for ticket in view["tickets"]:
        after = f" <- {'+'.join(str(ticket_id) for ticket_id in ticket['blockers'])}" if ticket["blockers"] else ""
        note = f" ({ticket['detail']})" if ticket["detail"] else ""
        lines.append(
            f"{ticket['id']} [{words[ticket['priority']]}|{words[ticket['status']]}|"
            f"{ticket['assigned_to'] or words['nobody']}] {ticket['title']}{after}{note}"
        )
    return "\n".join([*lines, f"Commands: {_MENU}"])


def _render_roster(view: dict[str, Any], words: dict[str, str]) -> str:
    lines = [f"Who has what, turn {view['turn']} with a limit of {view['limit']}.", view["objective"],
             f"Priority words, strongest first: {_scale(words).replace(' > ', ', ')}."]
    people = list(dict.fromkeys(ticket["assigned_to"] for ticket in view["tickets"]))
    for person in people:
        lines += ["", f"{person or words['nobody']}:"]
        for ticket in view["tickets"]:
            if ticket["assigned_to"] == person:
                after = f", only after {_join(ticket['blockers'])}" if ticket["blockers"] else ""
                note = f" ~ {ticket['detail']}" if ticket["detail"] else ""
                lines.append(
                    f"  * {ticket['id']}: {ticket['title']}, {words[ticket['priority']]} priority, "
                    f"{words[ticket['status']]}{after}{note}"
                )
    return "\n".join([*lines, "", f"Tools: {_MENU}."])


def _render_ledger(view: dict[str, Any], words: dict[str, str]) -> str:
    """Validation only: facts are split by attribute instead of by ticket."""

    def group(field: str, order: tuple[str, ...]) -> str:
        return "; ".join(
            f"{words[value]} = {', '.join(ids)}"
            for value in order
            if (ids := [str(ticket["id"]) for ticket in view["tickets"] if ticket[field] == value])
        )

    rows = view["tickets"]
    return "\n".join([
        f"Turn {view['turn']}, limit {view['limit']}. {view['objective']}",
        "Titles: " + "; ".join(f"{ticket['id']} = {ticket['title']}" for ticket in rows),
        "Priority: " + group("priority", ("high", "medium", "low")),
        "Status: " + group("status", ("open", "in_progress", "resolved")),
        "Assignee: " + "; ".join(f"{ticket['id']} = {ticket['assigned_to'] or words['nobody']}" for ticket in rows),
        "Prerequisites: " + ("; ".join(
            f"{ticket['id']} needs {_join(ticket['blockers'])}" for ticket in rows if ticket["blockers"]
        ) or "-"),
        "Remarks: " + ("; ".join(f"{ticket['id']}: {ticket['detail']}" for ticket in rows if ticket["detail"]) or "-"),
        f"Commands: {_MENU}",
    ])


# Labels a freeform layout can pick from. Fixed templates alone teach a handful
# of formats; new label, separator, and order combinations teach reading.
_LABELS = {
    "title": ("title", "topic", "issue", "name", "subject line"),
    "priority": ("priority", "importance", "weight", "rank"),
    "status": ("status", "progress", "phase", "condition"),
    "assignee": ("assignee", "handled by", "person", "taken by"),
    "after": ("needs first", "comes after", "prerequisites", "requires"),
    "remark": ("remark", "extra", "aside"),
}


def _render_freeform(view: dict[str, Any], words: dict[str, str]) -> str:
    """A layout drawn once per journey: labels, order, separators, and framing."""

    rng = random.Random(f"layout:{view['layout']}")
    label = {name: rng.choice(options) for name, options in _LABELS.items()}
    order = rng.sample(["title", "priority", "status", "assignee", "after"], 5)
    pair = rng.choice((": ", "=", " -> ", " is "))
    join = rng.choice((", ", " / ", " | ", " ;; ", "\n    "))
    opening = rng.choice(("ticket {}", "#{}", "({})", "{}.", "ID {}"))
    empty = rng.choice(("-", "n/a", "nothing"))
    upper = rng.random() < 0.3
    rows = []
    for ticket in view["tickets"]:
        value = {
            "title": ticket["title"],
            "priority": words[ticket["priority"]],
            "status": words[ticket["status"]],
            "assignee": ticket["assigned_to"] or words["nobody"],
            "after": " & ".join(str(ticket_id) for ticket_id in ticket["blockers"]) or empty,
            "remark": ticket["detail"],
        }
        names = [*order, "remark"] if ticket["detail"] else order
        cells = [
            f"{label[name].upper() if upper else label[name]}{pair}{value[name]}" for name in names
        ]
        rows.append(f"{opening.format(ticket['id'])}{join}{join.join(cells)}")
    frame = [f"Turn {view['turn']}, limit {view['limit']}.", view["objective"],
             f"{label['priority']} from most to least pressing: {_scale(words).replace(' > ', ', ')}."]
    rng.shuffle(frame)
    menu = f"{rng.choice(('Commands', 'Tools', 'Choices'))}: {_MENU}"
    body = "\n".join(rows)
    return "\n".join([menu, *frame, "", body] if rng.random() < 0.3 else [*frame, "", body, "", menu])


STYLES: dict[str, Callable[[dict[str, Any], dict[str, str]], str]] = {
    "fields": _render_fields,
    "tags": _render_tags,
    "brief": _render_brief,
    "roster": _render_roster,
    "ledger": _render_ledger,
    "freeform": _render_freeform,
}


def render_varied(
    style: str,
    words: int,
    tickets: list[dict[str, Any]],
    turn: int,
    limit: int,
    objective: str,
    layout: int = 0,
) -> str:
    """Describe the live state in one of the training wordings."""

    view = {"tickets": tickets, "turn": turn, "limit": limit, "objective": objective, "layout": layout}
    return STYLES[style](view, _WORDS[words])
