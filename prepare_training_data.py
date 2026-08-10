"""Generate deterministic SFT demonstrations from the rule-based expert.

The output is chat-style JSONL so Hugging Face Datasets and common SFT trainers
can load it directly. GRPO data is not precomputed here: GRPO must generate and
score fresh candidate actions against the live environment during training.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from experiment_splits import seeds_for_split
from policies import RuleBasedPolicy, SYSTEM_PROMPT
from rollouts import collect_episode
from tasks.definitions import TASK_NAMES


def build_sft_example(task_id: str, seed: int, step: dict) -> dict:
    """Turn one expert decision into a system/user/assistant training example."""

    return {
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": step["observation"]},
            {"role": "assistant", "content": json.dumps(step["action"], separators=(",", ":"))},
        ],
        "task_id": task_id,
        "seed": seed,
        "step": step["step"],
        "reward": step["reward"],
    }


def generate_split(
    output_dir: Path,
    split: str,
    episodes_per_task: int,
    observation_mode: str = "neutral",
) -> dict:
    """Collect expert rollouts for one split and write one JSON object per line."""

    policy = RuleBasedPolicy()
    output_path = output_dir / f"{split}.jsonl"
    episode_count = 0
    example_count = 0
    completed_count = 0
    # Stream rows instead of retaining the entire dataset in laptop memory.
    with output_path.open("w", encoding="utf-8") as output:
        for task_id in TASK_NAMES:
            for seed in seeds_for_split(split, episodes_per_task):
                rollout = collect_episode(
                    policy,
                    task_id,
                    seed,
                    observation_mode=observation_mode,
                )
                episode_count += 1
                completed_count += int(rollout.completed)
                for record in rollout.to_dict()["steps"]:
                    if record["action"] is None:
                        continue
                    output.write(json.dumps(build_sft_example(task_id, seed, record)) + "\n")
                    example_count += 1
    return {
        "file": output_path.name,
        "episodes": episode_count,
        "completed_episodes": completed_count,
        "examples": example_count,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=Path("data"))
    parser.add_argument("--train-episodes-per-task", type=int, default=100)
    parser.add_argument("--validation-episodes-per-task", type=int, default=20)
    parser.add_argument("--test-episodes-per-task", type=int, default=20)
    parser.add_argument(
        "--observation-mode",
        choices=("neutral", "guided"),
        default="neutral",
        help="Use neutral for honest training; guided exists only for legacy reproduction.",
    )
    args = parser.parse_args()
    split_sizes = {
        "train": args.train_episodes_per_task,
        "validation": args.validation_episodes_per_task,
        "test": args.test_episodes_per_task,
    }
    if any(size < 1 for size in split_sizes.values()):
        parser.error("all per-task episode counts must be at least 1")

    args.output_dir.mkdir(parents=True, exist_ok=True)
    manifest = {
        "format": "chat_messages_jsonl",
        "expert_policy": "rule",
        "generator": "jira-env-simulation/prepare_training_data.py",
        "observation_mode": args.observation_mode,
        "splits": {
            split: generate_split(
                args.output_dir,
                split,
                split_sizes[split],
                observation_mode=args.observation_mode,
            )
            for split in split_sizes
        },
    }
    (args.output_dir / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
