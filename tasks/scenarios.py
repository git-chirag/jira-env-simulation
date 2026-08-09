from __future__ import annotations

import copy
import random
import secrets
from typing import Any

from .definitions import TASKS


TITLE_POOLS = {
    "high": [
        "Checkout requests are failing",
        "Customer login is unavailable",
        "Payment authorization outage",
        "Production API error spike",
        "Account access incident",
        "Order submission failure",
        "Critical webhook delivery outage",
        "Customer portal unavailable",
    ],
    "medium": [
        "Webhook retry queue is delayed",
        "Reporting totals are inconsistent",
        "Mobile checkout crashes intermittently",
        "Monitoring alerts need correction",
        "Refund reconciliation is delayed",
        "Onboarding workflow needs repair",
        "Support automation is misrouting requests",
        "Invoice export requires correction",
    ],
    "low": [
        "Archive stale incident notes",
        "Refresh support documentation",
        "Remove deprecated dashboard warnings",
        "Clean up unused notification templates",
        "Update internal troubleshooting notes",
        "Reduce non-actionable alert noise",
        "Remove obsolete workflow labels",
        "Review old support attachments",
    ],
}

ASSIGNEES = ["alice", "bob", "charlie", "devon", "maya", "ops-bot"]


def build_task_scenario(task_id: str, seed: int | None = None) -> tuple[dict[str, Any], int]:
    """Create a reproducible, solvable variation of a task template."""
    if task_id not in TASKS:
        raise KeyError(f"Unknown task: {task_id}")

    effective_seed = seed if seed is not None else secrets.randbits(32)
    rng = random.Random(f"{task_id}:{effective_seed}")
    scenario = copy.deepcopy(TASKS[task_id])
    tickets = scenario["initial_tickets"]

    old_ids = [ticket["id"] for ticket in tickets]
    new_ids = rng.sample(range(100, 1000), len(tickets))
    id_map = dict(zip(old_ids, new_ids))
    used_titles: set[str] = set()

    for ticket in tickets:
        old_id = ticket["id"]
        ticket["id"] = id_map[old_id]

        if (
            ticket["status"] != "resolved"
            and not ticket.get("assigned_to")
            and ticket["priority"] != "high"
        ):
            ticket["priority"] = rng.choice([ticket["priority"], ticket["priority"], "medium"])

        available_titles = [
            title for title in TITLE_POOLS[ticket["priority"]]
            if title not in used_titles
        ]
        ticket["title"] = rng.choice(available_titles)
        used_titles.add(ticket["title"])

        if ticket.get("assigned_to"):
            ticket["assigned_to"] = rng.choice(ASSIGNEES)

    scenario["dependencies"] = {
        id_map[ticket_id]: [id_map[dependency_id] for dependency_id in dependency_ids]
        for ticket_id, dependency_ids in scenario.get("dependencies", {}).items()
    }
    rng.shuffle(tickets)
    scenario["scenario_seed"] = effective_seed
    return scenario, effective_seed
