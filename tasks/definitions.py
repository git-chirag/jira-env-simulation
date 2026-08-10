"""Difficulty templates from which seeded Jira scenarios are generated.

These dictionaries describe invariant task structure and maximum step budgets.
``tasks.scenarios`` copies and randomizes them, so this module is never mutated
during an episode.
"""

TASKS = {
    "easy": {
        "description": "Resolve the active urgent production issue cleanly while ignoring already-closed background work in the queue.",
        "ideal_action": "assign_ticket",
        "steps": [
            {"milestone": "review the visible queue"},
            {"milestone": "triage urgent ticket"},
            {"milestone": "confirm ownership"},
            {"milestone": "assign urgent ticket"},
            {"milestone": "move ticket into active work"},
            {"milestone": "resolve urgent ticket"},
            {"milestone": "close out the incident cleanly"},
        ],
        "initial_tickets": [
            {
                "id": 1,
                "title": "Fix login outage",
                "priority": "high",
                "status": "open",
                "assigned_to": None,
            },
            {
                "id": 2,
                "title": "Confirm billing banner copy",
                "priority": "medium",
                "status": "resolved",
                "assigned_to": "alice",
            },
            {
                "id": 3,
                "title": "Archive stale support attachment",
                "priority": "low",
                "status": "resolved",
                "assigned_to": "ops-bot",
            }
        ],
        "dependencies": {},
    },
    "medium": {
        "description": "Handle a realistic mixed queue where the urgent incident must be assigned and resolved before working through already-assigned follow-up tickets.",
        "ideal_action": "assign_ticket",
        "steps": [
            {"milestone": "review the mixed queue"},
            {"milestone": "triage the urgent ticket first"},
            {"milestone": "assign urgent ticket"},
            {"milestone": "move the urgent incident into active work"},
            {"milestone": "resolve urgent ticket"},
            {"milestone": "confirm downstream work is unblocked"},
            {"milestone": "review remaining assigned work"},
            {"milestone": "resolve assigned follow-up"},
            {"milestone": "clear the second assigned ticket"},
            {"milestone": "verify only low-value cleanup remains"},
            {"milestone": "complete the queue efficiently"},
        ],
        "initial_tickets": [
            {
                "id": 1,
                "title": "Restore checkout flow",
                "priority": "high",
                "status": "open",
                "assigned_to": None,
            },
            {
                "id": 2,
                "title": "Update onboarding copy",
                "priority": "medium",
                "status": "in_progress",
                "assigned_to": "alice",
            },
            {
                "id": 3,
                "title": "Repair webhook retry job",
                "priority": "medium",
                "status": "in_progress",
                "assigned_to": "bob",
            },
            {
                "id": 4,
                "title": "Refresh support FAQ",
                "priority": "low",
                "status": "resolved",
                "assigned_to": "ops-bot",
            },
            {
                "id": 5,
                "title": "Clean stale dashboard warnings",
                "priority": "low",
                "status": "open",
                "assigned_to": None,
            },
        ],
        "dependencies": {},
    },
    "hard": {
        "description": "Resolve a crowded production queue with strict priority discipline, multiple active tickets, and blocked follow-up work that should only be addressed after the incident is cleared.",
        "ideal_action": "assign_ticket",
        "steps": [
            {"milestone": "review the dependency-sensitive queue"},
            {"milestone": "identify the blocking incident"},
            {"milestone": "assign blocking incident"},
            {"milestone": "move the blocker into active work"},
            {"milestone": "resolve blocking incident"},
            {"milestone": "confirm dependency is cleared"},
            {"milestone": "review the newly available follow-up"},
            {"milestone": "resolve dependent follow-up"},
            {"milestone": "clear the second operational follow-up"},
            {"milestone": "close the remaining medium queue item"},
            {"milestone": "verify low-priority cleanup is already complete"},
            {"milestone": "avoid unnecessary admin churn"},
            {"milestone": "finish the queue with priority discipline"},
            {"milestone": "leave the state ready for handoff"},
            {"milestone": "preserve auditability across the backlog"},
        ],
        "initial_tickets": [
            {
                "id": 1,
                "title": "Payment outage investigation",
                "priority": "high",
                "status": "open",
                "assigned_to": None,
            },
            {
                "id": 2,
                "title": "Checkout monitoring regression",
                "priority": "medium",
                "status": "in_progress",
                "assigned_to": "alice",
            },
            {
                "id": 3,
                "title": "Refund reconciliation drift",
                "priority": "medium",
                "status": "in_progress",
                "assigned_to": "bob",
            },
            {
                "id": 4,
                "title": "Customer support macro cleanup",
                "priority": "medium",
                "status": "open",
                "assigned_to": None,
            },
            {
                "id": 5,
                "title": "Low-priority cleanup follow-up",
                "priority": "low",
                "status": "resolved",
                "assigned_to": "ops-bot",
            },
            {
                "id": 6,
                "title": "Warehouse alert noise reduction",
                "priority": "low",
                "status": "open",
                "assigned_to": None,
            },
            {
                "id": 7,
                "title": "Archive stale incident notes",
                "priority": "low",
                "status": "open",
                "assigned_to": None,
            },
        ],
        "dependencies": {
            2: [1],
            3: [1],
        },
    },
}

# A single canonical order avoids slightly different task lists across scripts.
TASK_NAMES = ["easy", "medium", "hard"]
