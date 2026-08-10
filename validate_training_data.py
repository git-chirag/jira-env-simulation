"""Validate generated SFT files and write human-readable dataset statistics.

Run this after ``prepare_training_data.py`` and before every upload. Validation
checks schema, action targets, reward bounds, seed splits, duplicate identities,
and accidental content overlap between train/validation/test.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path
from typing import Any

from experiment_splits import SPLIT_RANGES
from policies import extract_ticket_ids, normalize_action


EXPECTED_ROLES = ["system", "user", "assistant"]


def _content_hash(row: dict[str, Any]) -> str:
    messages = row["messages"]
    content = "\n".join(message["content"] for message in messages)
    return hashlib.sha256(content.encode("utf-8")).hexdigest()


def validate_split(
    path: Path,
    split: str,
    require_neutral: bool = True,
) -> tuple[dict[str, Any], set[str]]:
    """Validate one JSONL split and return summary statistics plus content hashes."""
    allowed_seeds = SPLIT_RANGES[split]
    identities: set[tuple[str, int, int]] = set()
    content_hashes: set[str] = set()
    actions: Counter[str] = Counter()
    tasks: Counter[str] = Counter()
    seeds: set[tuple[str, int]] = set()
    reward_total = 0.0
    guided_hint_rows = 0

    with path.open(encoding="utf-8") as source:
        for line_number, line in enumerate(source, start=1):
            try:
                row = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"{path}:{line_number}: invalid JSON") from exc

            messages = row.get("messages")
            if not isinstance(messages, list) or len(messages) != 3:
                raise ValueError(f"{path}:{line_number}: expected exactly three messages")
            roles = [message.get("role") for message in messages]
            if roles != EXPECTED_ROLES:
                raise ValueError(f"{path}:{line_number}: unexpected message roles {roles}")
            if not all(isinstance(message.get("content"), str) and message["content"] for message in messages):
                raise ValueError(f"{path}:{line_number}: every message needs non-empty content")
            user_content = messages[1]["content"]
            has_guided_hint = any(
                marker in user_content
                for marker in ("Recommended focus:", "The best next move", "The next move should")
            )
            guided_hint_rows += int(has_guided_hint)
            if require_neutral and has_guided_hint:
                raise ValueError(
                    f"{path}:{line_number}: guided next-action hint leaks the expert decision"
                )

            task_id = row.get("task_id")
            seed = row.get("seed")
            step = row.get("step")
            reward = row.get("reward")
            if task_id not in {"easy", "medium", "hard"}:
                raise ValueError(f"{path}:{line_number}: unknown task {task_id!r}")
            if not isinstance(seed, int) or seed not in allowed_seeds:
                raise ValueError(f"{path}:{line_number}: seed {seed!r} is outside the {split} split")
            if not isinstance(step, int) or step < 1:
                raise ValueError(f"{path}:{line_number}: invalid step {step!r}")
            if not isinstance(reward, (int, float)) or not 0.01 <= float(reward) <= 0.99:
                raise ValueError(f"{path}:{line_number}: reward is outside 0.01..0.99")

            action = normalize_action(messages[2]["content"])
            if action is None:
                raise ValueError(f"{path}:{line_number}: assistant action is not schema-valid")
            if action["ticket_id"] not in extract_ticket_ids(messages[1]["content"]):
                raise ValueError(f"{path}:{line_number}: action targets a ticket absent from the observation")

            identity = (task_id, seed, step)
            if identity in identities:
                raise ValueError(f"{path}:{line_number}: duplicate example identity {identity}")
            identities.add(identity)
            content_hashes.add(_content_hash(row))
            actions[action["action"]] += 1
            tasks[task_id] += 1
            seeds.add((task_id, seed))
            reward_total += float(reward)

    if not identities:
        raise ValueError(f"{path}: split is empty")
    rows = len(identities)
    return (
        {
            "file": path.name,
            "rows": rows,
            "episodes": len(seeds),
            "mean_expert_reward": round(reward_total / rows, 6),
            "task_distribution": dict(sorted(tasks.items())),
            "action_distribution": dict(sorted(actions.items())),
            "unique_content_rows": len(content_hashes),
            "guided_hint_rows": guided_hint_rows,
        },
        content_hashes,
    )


def validate_dataset(data_dir: Path, require_neutral: bool = True) -> dict[str, Any]:
    """Validate all splits and fail if identical examples cross split boundaries."""
    split_stats: dict[str, Any] = {}
    hashes: dict[str, set[str]] = {}
    for split in SPLIT_RANGES:
        path = data_dir / f"{split}.jsonl"
        if not path.is_file():
            raise FileNotFoundError(f"Missing dataset split: {path}")
        split_stats[split], hashes[split] = validate_split(
            path, split, require_neutral=require_neutral
        )

    overlap = {
        "train_validation": len(hashes["train"] & hashes["validation"]),
        "train_test": len(hashes["train"] & hashes["test"]),
        "validation_test": len(hashes["validation"] & hashes["test"]),
    }
    if any(overlap.values()):
        raise ValueError(f"Identical examples cross dataset splits: {overlap}")

    return {
        "validation_status": "passed",
        "splits": split_stats,
        "cross_split_duplicate_rows": overlap,
        "total_rows": sum(item["rows"] for item in split_stats.values()),
        "total_episodes": sum(item["episodes"] for item in split_stats.values()),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument(
        "--allow-guided",
        action="store_true",
        help="Allow legacy hint-bearing data for reproduction only.",
    )
    args = parser.parse_args()
    statistics = validate_dataset(args.data_dir, require_neutral=not args.allow_guided)
    output_path = args.data_dir / "statistics.json"
    output_path.write_text(json.dumps(statistics, indent=2), encoding="utf-8")
    print(json.dumps(statistics, indent=2))


if __name__ == "__main__":
    main()
