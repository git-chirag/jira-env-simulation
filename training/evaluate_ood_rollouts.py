"""Score scripted baselines and trained models on the out-of-distribution suite.

Scripted baselines need no GPU or token:

    python -m training.evaluate_ood_rollouts --policies scripted

Base and SFT models, on the same episodes (CUDA, Apple Silicon, or CPU):

    python -m training.evaluate_ood_rollouts --policies all

Finished episodes are saved as they complete, so rerunning the same command
continues after a disconnect.
"""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
import os
import random
import sys
from math import sqrt
from pathlib import Path
from statistics import mean
from typing import Any, Callable, Sequence

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from experiment_splits import seeds_for_split
from policies import Policy, PolicyDecision, RandomPolicy, RuleBasedPolicy
from rollouts import collect_episode
from server.jira_environment import JiraTaskEnvironment
from tasks.definitions import TASK_NAMES
from tasks.ood_scenarios import OOD_FAMILIES, build_ood_scenario, ood_seeds, suite_fingerprint
from training.analyze_rollouts import PRODUCTIVE_EFFECTS
from training.ood_environment import OODJiraEnvironment


# The familiar benchmark, run alongside so each OOD drop has a reference point.
CONTROL = "in_distribution"
SCRIPTED = ("rule_state", "rule_text", "random")
REQUIRED_CONFIG_KEYS = {
    "base_model", "models", "split", "episodes_per_family", "max_input_length",
    "max_new_tokens", "seed",
}
BOOTSTRAP_SAMPLES = 2000
# Any change to these files changes scores, so saved episodes stop being reusable.
SCORING_FILES = (
    "policies.py", "rollouts.py", "server/jira_environment.py", "tasks/graders.py",
    "tasks/definitions.py", "tasks/scenarios.py", "tasks/ood_scenarios.py",
    "training/ood_environment.py",
)

Episode = dict[str, Any]


def load_config(path: Path) -> dict[str, Any]:
    config = json.loads(path.read_text(encoding="utf-8"))
    missing = REQUIRED_CONFIG_KEYS - set(config)
    if missing:
        raise ValueError(f"OOD config is missing: {', '.join(sorted(missing))}")
    ood_seeds(config["split"], int(config["episodes_per_family"]))  # validates both
    names = [model["policy_name"] for model in config["models"]]
    if len(set(names)) != len(names) or set(names) & set(SCRIPTED):
        raise ValueError("Model policy names must be unique and not reuse a scripted name")
    return config


class StateReadingPolicy:
    """Give a scripted policy the training grammar whatever the model would see.

    The scripted rules parse one fixed format. Reading state directly separates
    "is this queue solvable by the rules" from "can a regex read new wording".
    """

    def __init__(self, inner: Policy, environment: JiraTaskEnvironment, name: str) -> None:
        self.name = name
        self._inner = inner
        self._environment = environment

    def decide(self, observation: str, history: Sequence[dict[str, Any]]) -> PolicyDecision:
        del observation
        text = JiraTaskEnvironment._build_neutral_observation(self._environment)
        return self._inner.decide(text, history)


def scripted_policy(name: str, environment: JiraTaskEnvironment, seed: int) -> Policy:
    if name == "rule_state":
        return StateReadingPolicy(RuleBasedPolicy(), environment, name)
    if name == "rule_text":
        policy = RuleBasedPolicy()
        policy.name = name
        return policy
    if name == "random":
        return StateReadingPolicy(RandomPolicy(seed), environment, name)
    raise ValueError(f"Unknown scripted policy: {name}")


def episode_specs(split: str, per_family: int) -> list[tuple[str, str, int]]:
    """List ``(group, task_id, seed)``, control episodes first."""

    # The control reuses the old test seeds, spread evenly over difficulties.
    counts = [per_family // 3 + (index < per_family % 3) for index in range(3)]
    control = [
        (CONTROL, task_id, seed)
        for task_id, count in zip(TASK_NAMES, counts)
        for seed in seeds_for_split("test", count)
    ]
    return control + [
        (family, build_ood_scenario(family, seed)["task_id"], seed)
        for family in OOD_FAMILIES
        for seed in ood_seeds(split, per_family)
    ]


def make_environment(group: str) -> JiraTaskEnvironment:
    return JiraTaskEnvironment() if group == CONTROL else OODJiraEnvironment(group)


def run_episode(
    group: str, task_id: str, seed: int,
    policy_for: Callable[[JiraTaskEnvironment], Policy],
) -> Episode:
    """Roll out one episode and keep the facts every metric is computed from."""

    environment = make_environment(group)
    policy = policy_for(environment)
    rollout = collect_episode(
        policy, task_id, seed, observation_mode="neutral", environment=environment
    )
    scenario = None if group == CONTROL else build_ood_scenario(group, seed)
    resolved = sum(step.info.get("action_effect") == "ticket_resolved" for step in rollout.steps)
    left = sum(ticket.status != "resolved" for ticket in environment._tickets)
    return {
        "group": group,
        "renderer": scenario["renderer"] if scenario else "canonical",
        "dependency_shape": scenario["dependency_shape"] if scenario else None,
        "queue_size": len(environment._tickets),
        "resolved_fraction": round(resolved / (resolved + left), 6),
        **rollout.to_dict(),
    }


def wilson_interval(successes: int, total: int) -> list[float]:
    """95% interval for a rate; stays informative at 0% and 100%."""

    z = 1.959964
    rate = successes / total
    scale = 1 + z * z / total
    centre = (rate + z * z / (2 * total)) / scale
    margin = z * sqrt(rate * (1 - rate) / total + z * z / (4 * total * total)) / scale
    return [round(max(0.0, centre - margin), 4), round(min(1.0, centre + margin), 4)]


def bootstrap_interval(strata: Sequence[Sequence[float]]) -> list[float]:
    """95% percentile interval for a mean, resampling episodes within each group."""

    rng = random.Random(0)
    total = sum(len(values) for values in strata)
    means = sorted(
        sum(sum(rng.choices(values, k=len(values))) for values in strata) / total
        for _ in range(BOOTSTRAP_SAMPLES)
    )
    return [
        round(means[int(0.025 * BOOTSTRAP_SAMPLES)], 4),
        round(means[int(0.975 * BOOTSTRAP_SAMPLES) - 1], 4),
    ]


def _by_group(episodes: Sequence[Episode], key: str = "group") -> dict[str, list[Episode]]:
    grouped: dict[str, list[Episode]] = {}
    for episode in episodes:
        grouped.setdefault(str(episode[key]), []).append(episode)
    return grouped


def summarize(episodes: Sequence[Episode], reference: dict[tuple[str, str, int], float]) -> dict[str, Any]:
    """Aggregate one policy; ``reference`` holds the state-reading rule's returns."""

    steps = [step for episode in episodes for step in episode["steps"]]
    effects = [step["info"].get("action_effect") for step in steps]
    actions = [(step["action"] or {}).get("action", "invalid") for step in steps]
    skipped = [
        step["info"]["skipped_urgent_work"] for step in steps if "skipped_urgent_work" in step["info"]
    ]
    completed = sum(episode["completed"] for episode in episodes)
    strata = list(_by_group(episodes).values())

    def interval(value: Callable[[Episode], float]) -> dict[str, Any]:
        return {
            "mean": round(mean(value(episode) for episode in episodes), 4),
            "ci95": bootstrap_interval([[value(episode) for episode in rows] for rows in strata]),
        }

    return {
        "episodes": len(episodes),
        "completed": completed,
        "completion_rate": round(completed / len(episodes), 4),
        "completion_ci95": wilson_interval(completed, len(episodes)),
        "tickets_resolved": interval(lambda episode: episode["resolved_fraction"]),
        "episode_return": interval(lambda episode: episode["total_reward"]),
        "return_vs_rule": interval(
            lambda episode: episode["total_reward"] / reference[episode_key(episode)]
        ),
        "steps": len(steps),
        "invalid_output_rate": round(sum(not step["valid_action"] for step in steps) / len(steps), 4),
        "productive_step_rate": round(sum(effect in PRODUCTIVE_EFFECTS for effect in effects) / len(steps), 4),
        # Only the OOD environment records this, so the control has no value.
        "skipped_urgent_work_rate": round(mean(skipped), 4) if skipped else None,
        "actions": {name: actions.count(name) for name in sorted(set(actions))},
    }


def episode_key(episode: Episode) -> tuple[str, str, int]:
    return episode["group"], episode["task_id"], episode["seed"]


def compare(candidate: Sequence[Episode], baseline: Sequence[Episode]) -> dict[str, Any]:
    """Paired completion difference on identical OOD episodes."""

    before = {episode_key(episode): episode for episode in baseline}
    if {episode_key(episode) for episode in candidate} != set(before):
        raise ValueError("Paired comparison needs identical episodes")
    differences: dict[str, list[float]] = {}
    for episode in candidate:
        other = before[episode_key(episode)]
        differences.setdefault(episode["group"], []).append(
            float(episode["completed"]) - float(other["completed"])
        )
    values = [value for rows in differences.values() for value in rows]
    return {
        "episodes": len(values),
        "completion_difference": round(mean(values), 4),
        "ci95": bootstrap_interval(list(differences.values())),
        "candidate_only_completed": values.count(1.0),
        "baseline_only_completed": values.count(-1.0),
    }


def report(results: dict[str, list[Episode]], config: dict[str, Any]) -> dict[str, Any]:
    """Build the full summary from per-policy episodes."""

    reference = {episode_key(episode): episode["total_reward"] for episode in results["rule_state"]}

    def ood(episodes: Sequence[Episode]) -> list[Episode]:
        return [episode for episode in episodes if episode["group"] != CONTROL]

    policies = {}
    for name, episodes in results.items():
        new_wording = [episode for episode in episodes if episode["renderer"] != "canonical"]
        policies[name] = {
            "ood_overall": summarize(ood(episodes), reference),
            "by_group": {
                group: summarize(rows, reference) for group, rows in _by_group(episodes).items()
            },
            "by_new_wording": {
                style: summarize(rows, reference)
                for style, rows in sorted(_by_group(new_wording, "renderer").items())
            },
        }
    models = [model["policy_name"] for model in config["models"] if model["policy_name"] in results]
    return {
        "split": config["split"],
        "episodes_per_family": int(config["episodes_per_family"]),
        "suite_fingerprint": suite_fingerprint(config["split"]),
        "scoring_code": scoring_hash(),
        "intervals": "completion: Wilson 95%; means: bootstrap 95% over episodes within group",
        "policies": policies,
        "paired_vs_first_model": {
            name: compare(ood(results[name]), ood(results[models[0]])) for name in models[1:]
        },
    }


def markdown_table(summary: dict[str, Any]) -> str:
    """Completion table with one row per group and one column per policy."""

    names = list(summary["policies"])
    lines = [
        "| Group | " + " | ".join(names) + " |",
        "| :--- |" + " ---: |" * len(names),
    ]

    def cell(metrics: dict[str, Any]) -> str:
        low, high = metrics["completion_ci95"]
        return f"{metrics['completed']}/{metrics['episodes']} ({low:.0%} to {high:.0%})"

    for group in (CONTROL, *OOD_FAMILIES):
        cells = [cell(summary["policies"][name]["by_group"][group]) for name in names]
        lines.append(f"| {group} | " + " | ".join(cells) + " |")
    overall = [cell(summary["policies"][name]["ood_overall"]) for name in names]
    return "\n".join(lines + ["| **OOD overall** | " + " | ".join(overall) + " |"])


def scoring_hash() -> str:
    digest = hashlib.sha256()
    for name in SCORING_FILES:
        # Ignore line endings so Windows and Linux checkouts agree.
        digest.update((PROJECT_ROOT / name).read_bytes().replace(b"\r\n", b"\n"))
    return digest.hexdigest()[:16]


def evaluate_policy(
    name: str,
    specs: Sequence[tuple[str, str, int]],
    policy_for: Callable[[JiraTaskEnvironment], Policy],
    path: Path,
    run_key: str,
) -> list[Episode]:
    """Run missing episodes, appending each to disk so an interrupted run resumes."""

    episodes: dict[tuple[str, str, int], Episode] = {}
    if path.exists():
        lines = path.read_text(encoding="utf-8").split("\n")
        # A disconnect can cut the final line short; drop it and rerun that episode.
        complete, tail = lines[:-1], lines[-1]
        for line in complete:
            episode = json.loads(line)
            if episode["run_key"] != run_key:
                raise SystemExit(
                    f"{path} was written by different code or settings. "
                    "Use another --output-dir or remove the old file."
                )
            episodes[episode_key(episode)] = episode
        if tail:
            path.write_text("".join(line + "\n" for line in complete), encoding="utf-8")
    with path.open("a", encoding="utf-8") as output:
        for number, spec in enumerate(specs, 1):
            if spec in episodes:
                continue
            episode = {"run_key": run_key, **run_episode(*spec, policy_for)}
            episodes[spec] = episode
            output.write(json.dumps(episode, ensure_ascii=False) + "\n")
            output.flush()
            if number % 10 == 0 or number == len(specs):
                print(f"{name}: {number}/{len(specs)} episodes", flush=True)
    return [episodes[spec] for spec in specs]


def run(config: dict[str, Any], output_dir: Path, which: str, device: str) -> dict[str, Any]:
    specs = episode_specs(config["split"], int(config["episodes_per_family"]))
    output_dir.mkdir(parents=True, exist_ok=True)
    code = scoring_hash()
    results: dict[str, list[Episode]] = {}
    for name in SCRIPTED:
        # One generator for the whole run keeps random episodes independent; it
        # must replay from the start, so scripted runs are never resumed.
        path = output_dir / f"{name}_rollouts.jsonl"
        path.unlink(missing_ok=True)
        rng = random.Random(int(config["seed"]))
        results[name] = evaluate_policy(
            name, specs,
            lambda environment, name=name: scripted_policy(name, environment, rng.randrange(2**32)),
            path, code,
        )

    if which == "all":
        import torch
        from transformers import set_seed

        from training.evaluate_sft_rollouts import QuantizedSFTPolicy

        if device == "auto":
            device = (
                "cuda" if torch.cuda.is_available()
                else "mps" if torch.backends.mps.is_available()
                else "cpu"
            )
        print(f"Running models on {device}", flush=True)
        for model in config["models"]:
            settings = {
                **{key: config[key] for key in ("base_model", "max_input_length", "max_new_tokens")},
                **model,
                "device": device,
            }
            set_seed(int(config["seed"]))
            policy = QuantizedSFTPolicy(settings, os.getenv("HF_TOKEN") or None)
            run_key = hashlib.sha256(
                (code + json.dumps(settings, sort_keys=True)).encode()
            ).hexdigest()[:16]
            results[policy.name] = evaluate_policy(
                policy.name, specs, lambda environment: policy,
                output_dir / f"{policy.name}_rollouts.jsonl", run_key,
            )
            del policy
            gc.collect()
            if device == "cuda":
                torch.cuda.empty_cache()

    summary = {**report(results, config), "device": device if which == "all" else None}
    (output_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    table = markdown_table(summary)
    (output_dir / "completion.md").write_text(table + "\n", encoding="utf-8")
    print(table)
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", type=Path, default=PROJECT_ROOT / "training/ood_eval_config.json")
    parser.add_argument("--policies", choices=("scripted", "all"), default="all")
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/ood"))
    parser.add_argument("--episodes-per-family", type=int, help="Override for a quick smoke run")
    parser.add_argument("--split", choices=("ood_dev", "ood_test"), help="Use ood_dev while debugging")
    parser.add_argument("--device", choices=("auto", "cuda", "mps", "cpu"), default="auto")
    args = parser.parse_args()
    config = load_config(args.config)
    if args.split:
        config["split"] = args.split
    if args.episodes_per_family is not None:
        config["episodes_per_family"] = args.episodes_per_family
    run(config, args.output_dir, args.policies, args.device)


if __name__ == "__main__":
    main()
