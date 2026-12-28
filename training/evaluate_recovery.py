"""Compare a GRPO candidate with its SFT starting policy on validation seeds.

The standard episodes are saturated, so they can only reveal regressions. The
recovery episodes start after a detour from the expert path, one per validation
scenario. They are not filtered by what either policy gets wrong: choosing the
SFT policy's failures would make any other policy look better.
"""

from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path
from typing import Any, Sequence


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from experiment_splits import seeds_for_split
from models import JiraTaskAction
from policies import SYSTEM_PROMPT, normalize_action
from tasks.definitions import TASK_NAMES
from training.failure_states import (
    Sampler,
    generate_candidate_states,
    load_policy,
    make_row,
)
from training.grpo import load_config, reconstruct_environment, score_priority_progress


def validation_starts(config: dict[str, Any]) -> dict[str, list[dict[str, Any]]]:
    """Build the fixed standard and recovery start states from validation seeds."""

    episodes = int(config["validation_episodes_per_task"])
    return {
        "recovery": generate_candidate_states(
            "validation",
            episodes,
            states_per_episode=1,
            detour_probability=float(config["detour_probability"]),
            seed=int(config["seed"]),
        ),
        "standard": [
            make_row(task_id, seed, [], "standard")
            for task_id in TASK_NAMES
            for seed in seeds_for_split("validation", episodes)
        ],
    }


def run_episodes(starts: Sequence[dict[str, Any]], sampler: Sampler) -> list[dict[str, Any]]:
    """Finish every episode greedily, batching one decision per live episode."""

    episodes = []
    for row in starts:
        env = reconstruct_environment(
            row["task_id"], row["seed"], row["state_step"], prefix_actions=row["prefix_actions"]
        )
        episodes.append(
            {
                "env": env,
                "text": row["prompt"][-1]["content"],
                "left": env.state.max_steps - env.state.step,
                "return": 0.0,
                "scores": [],
                "actions": [],
            }
        )
    while live := [e for e in episodes if e["left"] > 0 and not e["env"].state.done]:
        answers = sampler.greedy(
            [
                [
                    {"role": "system", "content": SYSTEM_PROMPT},
                    {"role": "user", "content": episode["text"]},
                ]
                for episode in live
            ]
        )
        for episode, answer in zip(live, answers, strict=True):
            env = episode["env"]
            action = normalize_action(answer)
            episode["left"] -= 1
            episode["actions"].append(action["action"] if action else "invalid")
            if action is None:
                episode["scores"].append(0.0)
                episode["return"] += 0.01
                continue
            episode["scores"].append(score_priority_progress(env, action))
            episode["return"] += env._rewards[-1]
            if not env.state.done:
                episode["text"] = env._build_observation()
    return [
        {
            "task_id": row["task_id"],
            "seed": row["seed"],
            "completed": all(t.status == "resolved" for t in episode["env"]._tickets),
            "return": round(episode["return"], 6),
            "action_score": sum(episode["scores"]) / len(episode["scores"]),
            "actions": episode["actions"],
        }
        for row, episode in zip(starts, episodes, strict=True)
    ]


METRICS = ("completed", "return", "action_score")


def compare_episodes(
    baseline: Sequence[dict[str, Any]], candidate: Sequence[dict[str, Any]], *, seed: int = 42,
    resamples: int = 2000,
) -> dict[str, Any]:
    """Report paired differences with bootstrap 95% intervals over scenarios."""

    keys = [(row["task_id"], row["seed"]) for row in baseline]
    if not keys or keys != [(row["task_id"], row["seed"]) for row in candidate]:
        raise ValueError("Both policies must be run on the same non-empty episodes")
    rng = random.Random(seed)
    size = len(keys)
    draws = [rng.choices(range(size), k=size) for _ in range(resamples)]
    result: dict[str, Any] = {"episodes": size}
    for metric in METRICS:
        differences = [
            float(after[metric]) - float(before[metric])
            for before, after in zip(baseline, candidate, strict=True)
        ]
        means = sorted(sum(differences[i] for i in draw) / size for draw in draws)
        result[metric] = {
            "baseline": round(sum(float(row[metric]) for row in baseline) / size, 6),
            "candidate": round(sum(float(row[metric]) for row in candidate) / size, 6),
            "difference": round(sum(differences) / size, 6),
            "difference_95": [
                round(means[int(resamples * 0.025)], 6),
                round(means[int(resamples * 0.975) - 1], 6),
            ],
        }
    return result


def decide(comparisons: dict[str, dict[str, Any]]) -> dict[str, Any]:
    """Require a clear recovery gain and no loss anywhere else."""

    recovery, standard = comparisons["recovery"], comparisons["standard"]
    checks = {
        "recovery_return_improved": recovery["return"]["difference_95"][0] > 0.0,
        "recovery_completion_not_worse": recovery["completed"]["difference"] >= 0.0,
        "recovery_action_score_not_worse": recovery["action_score"]["difference"] >= 0.0,
        "standard_completion_not_worse": standard["completed"]["difference"] >= 0.0,
        "standard_return_not_worse": standard["return"]["difference"] >= 0.0,
    }
    return {"beats_sft": all(checks.values()), "checks": checks}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("training/grpo_v3_config.json"))
    parser.add_argument("--candidate", help="Adapter path or repo; default is output_dir")
    parser.add_argument("--episodes-per-task", type=int, help="Override for a smaller run")
    parser.add_argument("--output", type=Path, help="Default is output_dir/validation.json")
    args = parser.parse_args()
    config = load_config(args.config)
    if args.episodes_per_task is not None:
        config["validation_episodes_per_task"] = args.episodes_per_task
    starts = validation_starts(config)
    episodes: dict[str, dict[str, Any]] = {}
    for name, adapter in (
        ("sft", config["sft_adapter_repo"]),
        ("candidate", args.candidate or config["output_dir"]),
    ):
        sampler = load_policy(config, adapter)
        episodes[name] = {group: run_episodes(rows, sampler) for group, rows in starts.items()}
        del sampler
    comparisons = {
        group: compare_episodes(episodes["sft"][group], episodes["candidate"][group])
        for group in starts
    }
    result = {**decide(comparisons), "comparisons": comparisons}
    output = args.output or Path(config["output_dir"]) / "validation.json"
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps({**result, "episodes": episodes}, indent=2), encoding="utf-8")
    print(json.dumps(result, indent=2))
    if not result["beats_sft"]:
        raise SystemExit(2)


if __name__ == "__main__":
    main()
