"""Measure how alike two sets of expert journeys are, and check test overlap.

    python -m training.journey_diversity --data-dir data/varied-v3 \
        --output reports/varied_v3/diversity.json

The old and new sets are compared at the same size, because counts of distinct
things grow with the number of journeys. Overlap is checked on the written
files, not on what the generator says it wrote.
"""

from __future__ import annotations

import argparse
import json
import random
import re
import sys
from collections import Counter
from difflib import SequenceMatcher
from pathlib import Path
from statistics import mean, median
from typing import Any, Iterable

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from tasks.ood_scenarios import (
    OOD_ASSIGNEES,
    OOD_DETAILS,
    OOD_FAMILIES,
    OOD_SEED_RANGES,
    OOD_TITLE_POOLS,
    build_ood_scenario,
)
from tasks.varied_scenarios import graph_shape, varied_seeds
from training.ood_environment import OODJiraEnvironment
from training.varied_journeys import (
    Journey,
    expert_action,
    original_journeys,
    reserved_suite_states,
    varied_journey,
)
from models import JiraTaskAction


PHRASE_WORDS = 5


def _ranked(counts: Counter) -> dict[str, int]:
    return {str(key): counts[key] for key in sorted(counts)}


def _sequence_similarity(sequences: list[str], pairs: int = 3000) -> float:
    """Mean match ratio of random journey pairs; 1.0 means identical."""

    rng = random.Random(0)
    return round(mean(
        SequenceMatcher(None, *rng.sample(sequences, 2), autojunk=False).ratio() for _ in range(pairs)
    ), 3)


def _priority_from_title(journeys: list[Journey]) -> float:
    """Accuracy of guessing priority from the title alone, on unseen journeys."""

    learned: dict[str, Counter] = {}
    overall: Counter = Counter()
    for journey in journeys[::2]:
        for title, priority in journey.tickets:
            learned.setdefault(title, Counter())[priority] += 1
            overall[priority] += 1
    fallback = overall.most_common(1)[0][0]
    guesses = [
        (learned[title].most_common(1)[0][0] if title in learned else fallback) == priority
        for journey in journeys[1::2]
        for title, priority in journey.tickets
    ]
    return round(mean(guesses), 3)


def describe(journeys: list[Journey]) -> dict[str, Any]:
    letters = {"assign_ticket": "A", "start_work": "S", "resolve_ticket": "R",
               "change_priority": "P", "add_comment": "C"}
    full = ["".join(letters[name] for name in journey.actions) for journey in journeys]
    expert = ["".join(letters[item.action["action"]] for item in journey.decisions) for journey in journeys]
    decisions = [item.state for journey in journeys for item in journey.decisions]
    lengths = [len(sequence) for sequence in full]
    shapes = Counter(graph_shape(journey.dependencies) for journey in journeys)
    return {
        "journeys": len(journeys),
        "completed": sum(journey.completed for journey in journeys),
        "distinct_action_sequences": len(set(full)),
        "distinct_action_sequences_without_mistakes": len(set(expert)),
        "most_common_sequence_share": round(Counter(full).most_common(1)[0][1] / len(full), 3),
        "mean_pairwise_sequence_similarity": _sequence_similarity(full),
        "distinct_lengths": len(set(lengths)),
        "length_min_median_max": [min(lengths), median(lengths), max(lengths)],
        "queue_sizes": _ranked(Counter(journey.queue_size for journey in journeys)),
        "distinct_dependency_shapes": len(set(shapes) - {"none"}),
        "distinct_starting_states": len({journey.decisions[0].state for journey in journeys
                                         if journey.decisions[0].step == 1}),
        "urgent_tickets_at_start": _ranked(Counter(
            sum(priority == "high" for _, priority in journey.tickets) for journey in journeys)),
        "expert_decisions": len(decisions),
        "distinct_decision_states": len(set(decisions)),
        "journeys_with_mistakes": sum(bool(journey.mistakes) for journey in journeys),
        "mistakes_by_kind": _ranked(Counter(kind for journey in journeys for kind in journey.mistakes)),
        "observation_styles": _ranked(Counter(journey.style for journey in journeys)),
        "priority_guessed_from_title": _priority_from_title(journeys),
    }


def phrases(text: str) -> set[tuple[str, ...]]:
    """Runs of consecutive words; numbers are dropped because IDs always differ."""

    words = re.findall(r"[a-z_']+", text.lower())
    return {tuple(words[i : i + PHRASE_WORDS]) for i in range(len(words) - PHRASE_WORDS + 1)}


def suite_observations(limit: int | None = None) -> Iterable[tuple[str, str]]:
    """Every observation on the expert's path through the test suite."""

    for split, seeds in OOD_SEED_RANGES.items():
        for family in OOD_FAMILIES:
            for seed in list(seeds)[:limit]:
                scenario = build_ood_scenario(family, seed)
                env = OODJiraEnvironment(family)
                text = env.reset(task_id=scenario["task_id"], seed=seed).text
                while not env.state.done:
                    yield scenario["renderer"], text
                    text = env.step(JiraTaskAction(**expert_action(env))).text


def overlap_with_suite(data_dir: Path) -> dict[str, Any]:
    """Compare the written varied rows with the whole reserved suite."""

    suite_states = reserved_suite_states()
    suite_texts, suite_phrases = set(), set()
    for renderer, text in suite_observations():
        suite_texts.add(text)
        if renderer != "canonical":
            suite_phrases |= phrases(text)
    suite_vocabulary = [
        *(title for titles in OOD_TITLE_POOLS.values() for title in titles), *OOD_DETAILS, *OOD_ASSIGNEES
    ]
    report: dict[str, Any] = {"suite_distinct_states": len(suite_states)}
    suite_seeds = {seed for seeds in OOD_SEED_RANGES.values() for seed in seeds}
    for split in ("train", "validation"):
        with (data_dir / f"{split}.jsonl").open(encoding="utf-8") as source:
            rows = [json.loads(line) for line in source]
        varied = [row for row in rows if row["source"] == "varied"]
        replayed: dict[int, dict[int, Any]] = {}
        states = same_text = shared_vocabulary = 0
        shared_phrases: set[tuple[str, ...]] = set()
        coverage: Counter = Counter()
        for row in varied:
            if row["seed"] not in replayed:
                replayed[row["seed"]] = {item.step: item for item in varied_journey(row["seed"]).decisions}
            decision = replayed[row["seed"]][row["step"]]
            text = row["messages"][1]["content"]
            if decision.observation != text or json.loads(row["messages"][2]["content"]) != decision.action:
                raise ValueError(f"Row {row['seed']}/{row['step']} does not match a fresh replay")
            states += decision.state in suite_states
            coverage.update(decision.situations)
            coverage["new_text_format"] += row["style"] != "canonical"
            coverage["right_after_a_mistake"] += bool(row["after_mistake"])
            coverage["new_format_and_blocked_and_urgent_or_unowned"] += (
                row["style"] != "canonical"
                and "blocked_ticket_in_queue" in decision.situations
                and bool({"several_urgent_tickets_available", "started_ticket_without_assignee_in_queue"}
                         & set(decision.situations))
            )
            same_text += text in suite_texts
            shared_vocabulary += any(phrase in text for phrase in suite_vocabulary)
            if row["style"] != "canonical":
                shared_phrases |= phrases(text) & suite_phrases
        report[split] = {
            "varied_rows": len(varied),
            "rows_with_suite_seed": sum(row["seed"] in suite_seeds for row in rows),
            "varied_rows_with_suite_state": states,
            "varied_rows_with_suite_text": same_text,
            "varied_rows_with_suite_title_owner_or_note": shared_vocabulary,
            f"shared_{PHRASE_WORDS}_word_phrases_in_new_wording": len(shared_phrases),
        }
        if any(value for key, value in report[split].items() if key != "varied_rows"):
            raise ValueError(f"The {split} data overlaps the test suite: {report[split]}")
        report[split]["coverage"] = dict(sorted(coverage.items()))
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data-dir", type=Path, default=Path("data/varied-v3"))
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    manifest = json.loads((args.data_dir / "manifest.json").read_text(encoding="utf-8"))
    original = original_journeys("train", 100)
    report = {
        "original": describe(original),
        "varied_same_size": describe([varied_journey(seed) for seed in varied_seeds("train")[:len(original)]]),
        "overlap_with_test_suite": overlap_with_suite(args.data_dir),
        "dataset": manifest["splits"],
    }
    text = json.dumps(report, indent=2)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(text + "\n", encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
