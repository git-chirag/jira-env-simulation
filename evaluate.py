"""Evaluate non-LLM baselines on held-out seeded scenarios.

This is deliberately independent of FastAPI so baseline measurements are fast.
Later, the trained local policy should plug into the same rollout function and
be compared using exactly these metrics and test seeds.
"""

from __future__ import annotations

import argparse
import json

from experiment_splits import seeds_for_split
from policies import RandomPolicy, RuleBasedPolicy
from rollouts import collect_episode
from tasks.definitions import TASK_NAMES


def main() -> None:
    """Run the selected baseline over every task and print aggregate JSON."""

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--policy", choices=("rule", "random"), default="rule")
    parser.add_argument("--split", choices=("train", "validation", "test"), default="test")
    parser.add_argument("--episodes-per-task", type=int, default=20)
    parser.add_argument(
        "--observation-mode",
        choices=("neutral", "guided"),
        default="neutral",
        help="Use neutral for current evaluation; guided is legacy reproduction only.",
    )
    parser.add_argument("--seed", type=int, default=42, help="Random-policy seed")
    args = parser.parse_args()

    policy = RuleBasedPolicy() if args.policy == "rule" else RandomPolicy(args.seed)
    rollouts = [
        collect_episode(
            policy,
            task_id,
            scenario_seed,
            observation_mode=args.observation_mode,
        )
        for task_id in TASK_NAMES
        for scenario_seed in seeds_for_split(args.split, args.episodes_per_task)
    ]
    result = {
        "policy": policy.name,
        "split": args.split,
        "observation_mode": args.observation_mode,
        "episodes": len(rollouts),
        "completion_rate": sum(item.completed for item in rollouts) / len(rollouts),
        "mean_episode_return": sum(item.total_reward for item in rollouts) / len(rollouts),
        "invalid_action_rate": sum(item.invalid_actions for item in rollouts)
        / max(1, sum(len(item.steps) for item in rollouts)),
        "mean_steps": sum(len(item.steps) for item in rollouts) / len(rollouts),
    }
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
