"""Generate varied expert journeys, including recovery from mistakes.

    python -m training.varied_journeys --output-dir data/varied-v3

A journey starts from a varied queue. A scripted agent sometimes makes a real
mistake in the environment, and the expert then carries on from wherever that
left the queue. Only expert decisions become training targets; mistakes never
do. The output mixes these rows with the original neutral examples, so SFT-v3
keeps the basic workflow. Nothing is uploaded.
"""

from __future__ import annotations

import argparse
import json
import random
import sys
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable, Optional

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from experiment_splits import seeds_for_split
from models import JiraTaskAction, JiraTaskObservation
from policies import SYSTEM_PROMPT, build_action_payload, normalize_action
from prepare_training_data import generate_split
from server.jira_environment import JiraTaskEnvironment, Ticket
from tasks.definitions import TASK_NAMES
from tasks.ood_scenarios import OOD_FAMILIES, OOD_SEED_RANGES
from tasks.varied_scenarios import (
    HELD_OUT_DEPENDENCIES,
    HELD_OUT_STYLE,
    build_varied_scenario,
    render_varied,
    split_for_seed,
    varied_seeds,
)
from training.ood_overlap import ood_expert_states, state_signature


MAX_MISTAKES = 4
REJECTED = ("skipped_step", "blocked_work", "redundant_work", "unknown_ticket")
ACCEPTED = ("wrong_order", "needless_admin")
# What the environment reports, in plain words. Successes are reported too, so
# seeing a result line is not itself a sign that something went wrong.
_RESULTS = {
    "ticket_assigned": "accepted, the assignee was set",
    "work_started": "accepted, work began",
    "ticket_resolved": "accepted, the ticket was resolved",
    "priority_changed": "accepted, the priority was changed",
    "comment_added": "accepted, the comment was saved",
    "ticket_not_found": "refused, no such ticket",
    "assignment_no_effect": "refused, it already had an assignee or was resolved",
    "start_failed_blocked": "refused, a prerequisite is unresolved",
    "start_failed_unassigned": "refused, it had no assignee",
    "start_no_effect": "refused, work had already begun or ended",
    "resolve_blocked_by_dependency": "refused, a prerequisite is unresolved",
    "resolve_failed_unassigned": "refused, it had no assignee",
    "resolve_failed_not_in_progress": "refused, no work was under way",
    "resolve_no_effect": "refused, nothing changed",
    "priority_change_no_effect": "refused, the priority was already that",
}


class VariedJiraEnvironment(JiraTaskEnvironment):
    """The ordinary environment with varied queues and wording; same rules."""

    def __init__(self, limit_slack: int = 3, show_results: bool = False) -> None:
        super().__init__()
        self._limit_slack = limit_slack
        self._show_results = show_results
        self._last_result: str | None = None

    def _build_scenario(self, task_id: str, seed: Optional[int]) -> tuple[dict[str, Any], int]:
        if seed is None:
            raise ValueError("Varied journeys need an explicit reserved seed")
        scenario = build_varied_scenario(seed)
        if task_id != scenario["task_id"]:
            raise ValueError(f"Varied seed {seed} is graded as {scenario['task_id']!r}")
        limit = scenario["minimum_steps"] + self._limit_slack
        self._last_result = None
        return {**scenario, "steps": [{"milestone": "work the queue"}] * limit}, seed

    def step(self, action: JiraTaskAction) -> JiraTaskObservation:
        observation = super().step(action)
        if self._done:
            return observation
        effect = (observation.metadata or {})["action_effect"]
        self._last_result = f"{action.action} for {action.ticket_id} was {_RESULTS[effect]}."
        # ``super().step`` built its text before this result was known.
        return observation.model_copy(update={"text": self._build_neutral_observation()})

    def _build_neutral_observation(self) -> str:
        scenario = self._task_def
        if scenario["style"] == "canonical":
            text = super()._build_neutral_observation()
        else:
            details = {ticket["id"]: ticket["detail"] for ticket in scenario["initial_tickets"]}
            text = render_varied(
                scenario["style"],
                scenario["words"],
                [
                    {
                        "id": ticket.id,
                        "title": ticket.title,
                        "priority": ticket.priority,
                        "status": ticket.status,
                        "assigned_to": ticket.assigned_to,
                        "blockers": self._dependencies.get(ticket.id, []),
                        "detail": details[ticket.id] if scenario["show_notes"] else "",
                    }
                    for ticket in self._tickets
                ],
                self._step_idx + 1,
                len(scenario["steps"]),
                scenario["description"],
                scenario["layout"],
            )
        if self._show_results and self._last_result:
            text += f"\nLast command: {self._last_result}"
        return text


def expert_action(env: JiraTaskEnvironment) -> dict[str, Any]:
    """The rule expert's choice, read from true state so any wording works."""

    ticket = env._select_focus_ticket()
    if ticket is None or env._is_blocked(ticket):
        raise RuntimeError("The queue has no available work")
    return build_action_payload(_next_move(ticket), ticket.id)


def _next_move(ticket: Ticket) -> str:
    if not ticket.assigned_to:
        return "assign_ticket"
    return "start_work" if ticket.status == "open" else "resolve_ticket"


def situations(env: JiraTaskEnvironment) -> tuple[str, ...]:
    """Name what makes the current decision hard, for coverage counts."""

    focus = env._select_focus_ticket()
    unresolved = [ticket for ticket in env._tickets if ticket.status != "resolved"]
    blocked = [ticket for ticket in unresolved if env._is_blocked(ticket)]
    rank = env.PRIORITY_RANK
    urgent = [ticket for ticket in unresolved if ticket.priority == "high" and ticket not in blocked]
    facts = {
        "blocked_ticket_in_queue": bool(blocked),
        "blocked_ticket_outranks_the_right_one": any(
            rank[ticket.priority] < rank[focus.priority] for ticket in blocked
        ),
        "several_urgent_tickets_available": len(urgent) > 1,
        "started_ticket_without_assignee_in_queue": any(
            ticket.status == "in_progress" and not ticket.assigned_to for ticket in unresolved
        ),
        "right_move_is_to_assign_started_work": focus.status == "in_progress" and not focus.assigned_to,
    }
    return tuple(name for name, present in facts.items() if present)


# Kept ahead of ordinary decisions, because plain sampling makes them scarce.
SCARCE_SITUATIONS = {
    "blocked_ticket_outranks_the_right_one",
    "several_urgent_tickets_available",
    "right_move_is_to_assign_started_work",
}


def propose_mistake(env: JiraTaskEnvironment, rng: random.Random) -> tuple[str, dict[str, Any]]:
    """Pick a mistake that is possible in the current state, by kind first."""

    options: dict[str, list[tuple[str, int]]] = {kind: [] for kind in (*REJECTED, *ACCEPTED)}
    focus = env._select_focus_ticket()
    for ticket in env._tickets:
        if ticket.status == "resolved":
            options["redundant_work"] += [("resolve_ticket", ticket.id), ("start_work", ticket.id)]
            continue
        blocked = env._is_blocked(ticket)
        if blocked:
            options["blocked_work"] += [("start_work", ticket.id), ("resolve_ticket", ticket.id)]
        elif not ticket.assigned_to:
            options["skipped_step"] += [("start_work", ticket.id), ("resolve_ticket", ticket.id)]
        elif ticket.status == "open":
            options["skipped_step"].append(("resolve_ticket", ticket.id))
        if ticket.assigned_to:
            options["redundant_work"].append(("assign_ticket", ticket.id))
            if ticket.status == "in_progress" and not blocked:
                options["redundant_work"].append(("start_work", ticket.id))
        if env.PRIORITY_RANK[ticket.priority] > env.PRIORITY_RANK[focus.priority] and (
            not blocked or not ticket.assigned_to
        ):
            options["wrong_order"].append((_next_move(ticket), ticket.id))
        options["needless_admin"] += [("change_priority", ticket.id), ("add_comment", ticket.id)]
    known = {ticket.id for ticket in env._tickets}
    options["unknown_ticket"] = [
        (name, ticket_id)
        for name in ("assign_ticket", "start_work", "resolve_ticket")
        if (ticket_id := rng.randrange(100, 100_000)) not in known
    ]
    kind = rng.choice([name for name, moves in options.items() if moves])
    name, ticket_id = rng.choice(options[kind])
    action = build_action_payload(name, ticket_id)
    if name == "change_priority":
        current = env._get_ticket(ticket_id).priority
        action["priority"] = rng.choice([level for level in env.PRIORITY_RANK if level != current])
    return kind, action


@dataclass
class Decision:
    """One expert decision and the state it was made in."""

    observation: str
    action: dict[str, Any]
    state: str
    step: int
    reward: float = 0.0
    after_mistake: str | None = None
    situations: tuple[str, ...] = ()


@dataclass
class Journey:
    """A full episode: expert decisions plus any mistakes made on the way."""

    task_id: str
    seed: int
    queue_size: int
    dependencies: dict[int, list[int]]
    tickets: list[tuple[str, str]]  # (title, starting priority)
    style: str = "canonical"
    decisions: list[Decision] = field(default_factory=list)
    actions: list[str] = field(default_factory=list)
    mistakes: list[str] = field(default_factory=list)
    completed: bool = False


def run_journey(
    env: JiraTaskEnvironment,
    task_id: str,
    seed: int,
    *,
    rng: random.Random,
    mistake_rate: float = 0.0,
    stop_before: int | None = None,
) -> Journey:
    """Play one episode with the expert, interrupted by occasional mistakes.

    ``stop_before`` leaves ``env`` waiting for the decision at that step.
    """

    text = env.reset(task_id=task_id, seed=seed, observation_mode="neutral").text
    journey = Journey(
        task_id, seed, len(env._tickets), dict(env._dependencies),
        [(ticket.title, ticket.priority) for ticket in env._tickets],
        env._task_def.get("style", "canonical"),
    )
    last_mistake: tuple[str, dict[str, Any]] | None = None
    while not env.state.done:
        if len(journey.mistakes) < MAX_MISTAKES and rng.random() < mistake_rate:
            # Sometimes the same mistake again: getting stuck is a real failure mode.
            if last_mistake is None or last_mistake[0] not in REJECTED or rng.random() < 0.6:
                last_mistake = propose_mistake(env, rng)
            kind, action = last_mistake
            text = env.step(JiraTaskAction(**action)).text
            journey.actions.append(action["action"])
            journey.mistakes.append(kind)
            continue
        if env.state.step + 1 == stop_before:
            break
        action = expert_action(env)
        decision = Decision(
            text, action, state_signature(env), env.state.step + 1,
            after_mistake=last_mistake[0] if last_mistake else None,
            situations=situations(env),
        )
        observation = env.step(JiraTaskAction(**action))
        text, decision.reward = observation.text, float(observation.reward)
        last_mistake = None
        journey.actions.append(action["action"])
        journey.decisions.append(decision)
    journey.completed = all(ticket.status == "resolved" for ticket in env._tickets)
    return journey


def _play_varied(seed: int, stop_before: int | None = None) -> tuple[Journey, JiraTaskEnvironment]:

    rng = random.Random(f"journey:{seed}")
    mistake_rate = rng.choice((0.0, 0.0, 0.15, 0.3, 0.5))
    # Each mistake costs at most one step, so this always leaves room to finish.
    slack = (MAX_MISTAKES if mistake_rate else 1) + rng.randint(0, 5)
    env = VariedJiraEnvironment(slack, show_results=rng.random() < 0.5)
    journey = run_journey(
        env, build_varied_scenario(seed)["task_id"], seed,
        rng=rng, mistake_rate=mistake_rate, stop_before=stop_before,
    )
    return journey, env


def varied_journey(seed: int) -> Journey:
    """Build the one journey that belongs to a reserved seed."""

    return _play_varied(seed)[0]


def environment_before(seed: int, step: int) -> JiraTaskEnvironment:
    """Rebuild the live environment as it stood before one expert decision."""

    return _play_varied(seed, stop_before=step)[1]


def original_journeys(split: str, episodes_per_task: int) -> list[Journey]:
    """The journeys behind the existing neutral dataset."""

    return [
        run_journey(JiraTaskEnvironment(), task_id, seed, rng=random.Random(0))
        for task_id in TASK_NAMES
        for seed in seeds_for_split(split, episodes_per_task)
    ]


def reserved_suite_states() -> set[str]:
    """Every state on the expert's path through the whole reserved test suite."""

    return {
        state
        for split in OOD_SEED_RANGES
        for family in OOD_FAMILIES
        for episode in ood_expert_states(family, split)
        for state in episode
    }


def select_decisions(
    journey: Journey, excluded: set[str], limit: int
) -> tuple[list[Decision], int]:
    """Drop excluded states, then prefer the start, recoveries, and scarce cases.

    Consecutive decisions in a long queue are near copies, so a cap buys more
    distinct journeys for the same amount of training.
    """

    allowed = [decision for decision in journey.decisions if decision.state not in excluded]
    dropped = len(journey.decisions) - len(allowed)
    rng = random.Random(f"select:{journey.seed}")
    order = sorted(
        allowed,
        key=lambda item: (
            item is not journey.decisions[0],
            item.after_mistake is None and not SCARCE_SITUATIONS & set(item.situations),
            rng.random(),
        ),
    )
    return sorted(order[:limit], key=lambda item: item.step), dropped


def to_row(journey: Journey, decision: Decision) -> dict[str, Any]:
    return {
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": decision.observation},
            {"role": "assistant", "content": json.dumps(decision.action, separators=(",", ":"))},
        ],
        "task_id": journey.task_id,
        "seed": journey.seed,
        "step": decision.step,
        "reward": decision.reward,
        "source": "varied",
        "style": journey.style,
        "after_mistake": decision.after_mistake or "",
    }


def validate_rows(rows: Iterable[dict[str, Any]], split: str) -> None:
    """Check varied rows independently of how they were generated."""

    seen: set[tuple[int, int]] = set()
    for row in rows:
        where = f"varied {split} seed {row['seed']} step {row['step']}"
        if split_for_seed(row["seed"]) != split:
            raise ValueError(f"{where}: seed belongs to another split")
        if (row["seed"], row["step"]) in seen:
            raise ValueError(f"{where}: duplicate decision")
        seen.add((row["seed"], row["step"]))
        _, user, assistant = (message["content"] for message in row["messages"])
        action = normalize_action(assistant)
        if action is None or action["action"] not in {"assign_ticket", "start_work", "resolve_ticket"}:
            raise ValueError(f"{where}: target is not an expert workflow action")
        if str(action["ticket_id"]) not in user:
            raise ValueError(f"{where}: target ticket is not visible")
        if any(marker in user for marker in ("Recommended", "best next", "next move")):
            raise ValueError(f"{where}: observation hints at the answer")
        if split == "train" and row["style"] == HELD_OUT_STYLE:
            raise ValueError(f"{where}: validation-only wording in training")


def _write(path: Path, rows: list[dict[str, Any]]) -> None:
    path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")


def generate(
    output_dir: Path, *, train_journeys: int, validation_journeys: int, decisions_per_journey: int
) -> dict[str, Any]:
    """Write train, validation, and the untouched original test split."""

    output_dir.mkdir(parents=True, exist_ok=True)
    neutral: dict[str, list[dict[str, Any]]] = {}
    for split, episodes in (("train", 100), ("validation", 20), ("test", 20)):
        generate_split(output_dir, split, episodes)
        with (output_dir / f"{split}.jsonl").open(encoding="utf-8") as source:
            neutral[split] = [
                {**json.loads(line), "source": "neutral", "style": "canonical", "after_mistake": ""}
                for line in source
            ]

    reserved = reserved_suite_states()
    # Validation also avoids every training state, so it measures new situations.
    training_states = {
        decision.state for journey in original_journeys("train", 100) for decision in journey.decisions
    }
    manifest: dict[str, Any] = {
        "format": "chat_messages_jsonl",
        "generator": "python -m training.varied_journeys",
        "observation_mode": "neutral",
        "held_out_from_training": {"style": HELD_OUT_STYLE, "dependencies": HELD_OUT_DEPENDENCIES},
        "splits": {},
    }
    for split, count in (("train", train_journeys), ("validation", validation_journeys)):
        excluded = reserved if split == "train" else reserved | training_states
        rows, dropped, used = [], 0, 0
        for seed in varied_seeds(split)[:count]:
            journey = varied_journey(seed)
            if not journey.completed:
                raise RuntimeError(f"Varied seed {seed} did not finish")
            chosen, skipped = select_decisions(journey, excluded, decisions_per_journey)
            dropped += skipped
            used += bool(chosen)
            rows += [to_row(journey, decision) for decision in chosen]
            if split == "train":
                training_states.update(decision.state for decision in chosen)
        validate_rows(rows, split)
        _write(output_dir / f"{split}.jsonl", neutral[split] + rows)
        manifest["splits"][split] = {
            "rows": len(neutral[split]) + len(rows),
            "neutral_rows": len(neutral[split]),
            "varied_rows": len(rows),
            "varied_journeys": used,
            "varied_rows_after_mistake": sum(bool(row["after_mistake"]) for row in rows),
            "dropped_states_seen_elsewhere": dropped,
            "varied_styles": dict(sorted(Counter(row["style"] for row in rows).items())),
            "varied_actions": dict(
                sorted(Counter(json.loads(row["messages"][2]["content"])["action"] for row in rows).items())
            ),
        }
    _write(output_dir / "test.jsonl", neutral["test"])
    manifest["splits"]["test"] = {"rows": len(neutral["test"]), "neutral_rows": len(neutral["test"])}
    (output_dir / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--output-dir", type=Path, default=Path("data/varied-v3"))
    parser.add_argument("--train-journeys", type=int, default=1200)
    parser.add_argument("--validation-journeys", type=int, default=120)
    parser.add_argument("--decisions-per-journey", type=int, default=6)
    args = parser.parse_args()
    for split, count in (("train", args.train_journeys), ("validation", args.validation_journeys)):
        if not 1 <= count <= len(varied_seeds(split)):
            parser.error(f"--{split}-journeys must be between 1 and {len(varied_seeds(split))}")
    if args.decisions_per_journey < 1:
        parser.error("--decisions-per-journey must be at least 1")
    print(json.dumps(generate(
        args.output_dir,
        train_journeys=args.train_journeys,
        validation_journeys=args.validation_journeys,
        decisions_per_journey=args.decisions_per_journey,
    ), indent=2))


if __name__ == "__main__":
    main()
