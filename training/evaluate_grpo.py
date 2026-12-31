"""Compare a GRPO candidate with its SFT starting policy.

By default this uses validation seeds: varied journeys that neither training
stage saw, plus standard episodes, which are saturated and can only reveal
regressions. Journeys are not filtered by what either policy gets wrong:
choosing the SFT policy's failures would make any other policy look better.

``--original-test`` instead runs the original 60 test episodes. Use it, and the
harder suite, only after the validation comparison has passed.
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
from policies import normalize_action
from tasks.definitions import TASK_NAMES
from tasks.varied_scenarios import build_varied_scenario, varied_seeds
from training.failure_states import FIRST_VALIDATION_SEED, Sampler, load_policy, make_prompt
from training.grpo import journey_environment, load_config, score_priority_progress


def standard_starts(split: str, episodes_per_task: int) -> list[tuple[str, int]]:
    return [(task, seed) for task in TASK_NAMES for seed in seeds_for_split(split, episodes_per_task)]


def validation_starts(config: dict[str, Any]) -> dict[str, list[tuple[str, int]]]:
    """List the fixed ``(task_id, seed)`` episodes, grouped."""

    seeds = [seed for seed in varied_seeds("validation") if seed >= FIRST_VALIDATION_SEED]
    return {
        "varied": [
            (build_varied_scenario(seed)["task_id"], seed)
            for seed in seeds[: int(config["validation_journeys"])]
        ],
        "standard": standard_starts("validation", int(config["validation_standard_per_task"])),
    }


def run_episodes(
    starts: Sequence[tuple[str, int]], sampler: Sampler, make_env=journey_environment
) -> list[dict[str, Any]]:
    """Finish every episode greedily, batching one decision per live episode."""

    episodes = []
    for task_id, seed in starts:
        env = make_env(seed)
        text = env.reset(task_id=task_id, seed=seed, observation_mode="neutral").text
        episodes.append(
            {
                "env": env,
                "text": text,
                "left": env.state.max_steps - env.state.step,
                "earlier": len(env._rewards),
                "scores": [],
                "actions": [],
                "invalid": 0,
            }
        )
    while live := [e for e in episodes if e["left"] > 0 and not e["env"].state.done]:
        print(f"{len(live)}/{len(episodes)} episodes still running", flush=True)
        answers = sampler.greedy([make_prompt(episode["text"]) for episode in live])
        for episode, answer in zip(live, answers, strict=True):
            env = episode["env"]
            action = normalize_action(answer)
            episode["left"] -= 1
            if action is None:
                episode["actions"].append("invalid")
                episode["scores"].append(0.0)
                episode["invalid"] += 1
                env.add_idle_credit(0.01)
                continue
            episode["actions"].append(f"{action['action']}:{action['ticket_id']}")
            episode["scores"].append(score_priority_progress(env, action))
            if not env.state.done:
                episode["text"] = env._build_observation()
    return [
        {
            "task_id": task_id,
            "seed": seed,
            "completed": all(t.status == "resolved" for t in episode["env"]._tickets),
            "return": round(sum(episode["env"]._rewards[episode["earlier"] :]) + 0.01 * episode["invalid"], 6),
            "action_score": sum(episode["scores"]) / len(episode["scores"]),
            "stuck": len(episode["actions"]) >= 3 and len(set(episode["actions"][-3:])) == 1,
            "actions": episode["actions"],
        }
        for (task_id, seed), episode in zip(starts, episodes, strict=True)
    ]


METRICS = ("completed", "return", "action_score", "stuck")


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
    """Require a clear gain on varied journeys and no loss anywhere else."""

    varied, standard = comparisons["varied"], comparisons["standard"]
    checks = {
        "varied_return_improved": varied["return"]["difference_95"][0] > 0.0,
        "varied_completion_not_worse": varied["completed"]["difference"] >= 0.0,
        "varied_action_score_not_worse": varied["action_score"]["difference"] >= 0.0,
        "varied_stuck_rate_not_worse": varied["stuck"]["difference"] <= 0.0,
        **no_regression(standard),
    }
    return {"passed": all(checks.values()), "checks": checks}


def no_regression(standard: dict[str, Any]) -> dict[str, bool]:
    return {
        "standard_completion_not_worse": standard["completed"]["difference"] >= 0.0,
        "standard_return_not_worse": standard["return"]["difference"] >= 0.0,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("training/grpo_v3_config.json"))
    parser.add_argument("--candidate", help="Adapter path or repo; default is output_dir")
    parser.add_argument("--journeys", type=int, help="Override for a smaller run")
    parser.add_argument("--original-test", action="store_true", help="Run the original 60 episodes")
    parser.add_argument("--output", type=Path, help="Default is a file in output_dir")
    args = parser.parse_args()
    config = load_config(args.config)
    if args.journeys is not None:
        config["validation_journeys"] = args.journeys
    starts = (
        {"standard": standard_starts("test", 20)}
        if args.original_test
        else validation_starts(config)
    )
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
    if args.original_test:
        checks = no_regression(comparisons["standard"])
        verdict = {"passed": all(checks.values()), "checks": checks}
    else:
        verdict = decide(comparisons)
    result = {**verdict, "comparisons": comparisons}
    name = "original_test.json" if args.original_test else "validation.json"
    output = args.output or Path(config["output_dir"]) / name
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps({**result, "episodes": episodes}, indent=2), encoding="utf-8")
    print(json.dumps(result, indent=2))
    if not result["passed"]:
        raise SystemExit(2)


if __name__ == "__main__":
    main()
