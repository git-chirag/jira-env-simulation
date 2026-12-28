"""Measure how many evaluation decisions repeat a state seen in training.

A state is compared after dropping IDs, titles, and owner names. What remains
is each ticket's priority, status, whether it is owned, and the dependency
graph. Ticket order is ignored too, which can only increase reported overlap.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Iterable

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from experiment_splits import seeds_for_split
from models import JiraTaskAction
from policies import RuleBasedPolicy
from server.jira_environment import JiraTaskEnvironment
from tasks.definitions import TASK_NAMES
from tasks.ood_scenarios import OOD_FAMILIES, build_ood_scenario, ood_seeds
from training.ood_environment import OODJiraEnvironment


def state_signature(env: JiraTaskEnvironment) -> str:
    """Name-free signature of the live queue, equal for relabelled states."""

    blockers = {ticket.id: env._dependencies.get(ticket.id, []) for ticket in env._tickets}
    labels = {
        ticket.id: f"{ticket.priority}/{ticket.status}/{bool(ticket.assigned_to)}"
        for ticket in env._tickets
    }
    # Repeatedly fold neighbours into each label (Weisfeiler-Lehman refinement).
    # The rare graphs this cannot separate count as overlap, never as novelty.
    for _ in range(len(labels)):
        if not any(blockers.values()):
            break
        ranks = {label: rank for rank, label in enumerate(sorted(set(labels.values())))}
        rank = {ticket_id: ranks[label] for ticket_id, label in labels.items()}
        base = {ticket_id: label.split("|", 1)[0] for ticket_id, label in labels.items()}
        updated = {
            ticket_id: f"{base[ticket_id]}|{rank[ticket_id]}"
            f"|{sorted(rank[item] for item in blockers[ticket_id])}"
            f"|{sorted(rank[item] for item in labels if ticket_id in blockers[item])}"
            for ticket_id in labels
        }
        if len(set(updated.values())) == len(set(labels.values())):
            labels = updated
            break
        labels = updated
    return json.dumps(sorted(labels.values()))


def _expert_states(env: JiraTaskEnvironment, task_id: str, seed: int) -> list[str]:
    env.reset(task_id=task_id, seed=seed, observation_mode="neutral")
    expert = RuleBasedPolicy()
    signatures = []
    while not env.state.done:
        signatures.append(state_signature(env))
        # Call the base renderer so the expert can read every OOD wording.
        text = JiraTaskEnvironment._build_neutral_observation(env)
        env.step(JiraTaskAction(**expert.decide(text, []).action))
    return signatures


def expert_states(split: str, limit: int | None = None) -> list[str]:
    """Signatures at every expert decision on an ordinary split."""

    return [
        signature
        for task_id in TASK_NAMES
        for seed in seeds_for_split(split, limit)
        for signature in _expert_states(JiraTaskEnvironment(), task_id, seed)
    ]


def ood_expert_states(family: str, split: str, limit: int | None = None) -> list[list[str]]:
    """Signatures at every expert decision, grouped by OOD episode."""

    return [
        _expert_states(OODJiraEnvironment(family), build_ood_scenario(family, seed)["task_id"], seed)
        for seed in ood_seeds(split, limit)
    ]


def _overlap(states: Iterable[str], seen: set[str]) -> dict[str, Any]:
    materialized = list(states)
    matched = sum(state in seen for state in materialized)
    return {
        "decisions": len(materialized),
        "seen_in_training": matched,
        "overlap_rate": round(matched / len(materialized), 6),
    }


def overlap_report(split: str = "ood_test", episodes_per_family: int | None = None) -> dict[str, Any]:
    """Compare against all 1,000 training seeds per task, not only the 100 used."""

    published = set(expert_states("train", 100))
    seen = set(expert_states("train"))
    families = {}
    for family in OOD_FAMILIES:
        episodes = ood_expert_states(family, split, episodes_per_family)
        families[family] = {
            **_overlap((state for episode in episodes for state in episode), seen),
            "starting_states_seen": sum(episode[0] in seen for episode in episodes),
            "episodes": len(episodes),
        }
    return {
        "training_states_first_100_seeds": len(published),
        "training_states_all_1000_seeds": len(seen),
        "original_test_split_vs_first_100_seeds": _overlap(expert_states("test", 20), published),
        "ood_split": split,
        "ood_families_vs_all_1000_seeds": families,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split", choices=("ood_dev", "ood_test"), default="ood_test")
    parser.add_argument("--episodes-per-family", type=int)
    args = parser.parse_args()
    print(json.dumps(overlap_report(args.split, args.episodes_per_family), indent=2))


if __name__ == "__main__":
    main()
