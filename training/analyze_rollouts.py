"""Audit rollout behavior and GRPO training signal from local or public artifacts.

The aggregate completion score is not enough to diagnose a failed agent. This
utility counts action/effect collapse, no-progress transitions, focus selection,
reward distributions, and zero-gradient GRPO groups. Sources may be local paths
or public HTTP(S) URLs.
"""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path
from statistics import mean
from typing import Any, Iterable
from urllib.request import urlopen


PRODUCTIVE_EFFECTS = {"ticket_assigned", "work_started", "ticket_resolved"}


def _read_text(source: str) -> str:
    if source.startswith(("https://", "http://")):
        with urlopen(source, timeout=30) as response:  # nosec B310 - explicit CLI source
            return response.read().decode("utf-8")
    return Path(source).read_text(encoding="utf-8")


def load_jsonl(source: str) -> list[dict[str, Any]]:
    """Load non-empty JSONL rows from a path or URL."""

    return [json.loads(line) for line in _read_text(source).splitlines() if line.strip()]


def load_json(source: str) -> dict[str, Any]:
    """Load one JSON object from a path or URL."""

    value = json.loads(_read_text(source))
    if not isinstance(value, dict):
        raise ValueError(f"Expected a JSON object from {source}")
    return value


def summarize_rollouts(rows: Iterable[dict[str, Any]]) -> dict[str, Any]:
    """Expose behavioral failure modes hidden by the overall return."""

    episodes = list(rows)
    if not episodes:
        raise ValueError("Cannot audit empty rollouts")
    steps = [step for episode in episodes for step in episode.get("steps", [])]
    if not steps:
        raise ValueError("Rollouts contain no steps")

    actions = Counter(
        str((step.get("action") or {}).get("action", "invalid")) for step in steps
    )
    effects = Counter(str((step.get("info") or {}).get("action_effect", "unknown")) for step in steps)
    rewards = Counter(f"{float(step.get('reward', 0.0)):.3f}" for step in steps)
    dominant_action, dominant_count = actions.most_common(1)[0]
    repeated = 0
    for episode in episodes:
        names = [str((step.get("action") or {}).get("action", "invalid")) for step in episode.get("steps", [])]
        repeated += sum(left == right for left, right in zip(names, names[1:]))
    possible_repeats = sum(max(0, len(episode.get("steps", [])) - 1) for episode in episodes)
    productive = sum(effects[name] for name in PRODUCTIVE_EFFECTS)
    selected_focus = sum(
        bool((step.get("info") or {}).get("selected_recommended_ticket")) for step in steps
    )
    return {
        "episodes": len(episodes),
        "steps": len(steps),
        "completion_rate": round(
            sum(bool(episode.get("completed")) for episode in episodes) / len(episodes), 6
        ),
        "mean_episode_return": round(
            mean(float(episode.get("total_reward", 0.0)) for episode in episodes), 6
        ),
        "invalid_action_rate": round(
            sum(int(episode.get("invalid_actions", 0)) for episode in episodes) / len(steps), 6
        ),
        "mean_steps": round(mean(len(episode.get("steps", [])) for episode in episodes), 6),
        "action_counts": dict(actions.most_common()),
        "effect_counts": dict(effects.most_common()),
        "reward_counts": dict(rewards.most_common()),
        "dominant_action": dominant_action,
        "dominant_action_rate": round(dominant_count / len(steps), 6),
        "productive_transition_rate": round(productive / len(steps), 6),
        "same_action_repeat_rate": round(repeated / max(1, possible_repeats), 6),
        "focus_ticket_selection_rate": round(selected_focus / len(steps), 6),
    }


def summarize_trainer_state(state: dict[str, Any]) -> dict[str, Any]:
    """Quantify whether grouped rewards supplied useful policy gradients."""

    logs = [row for row in state.get("log_history", []) if "reward_std" in row]
    if not logs:
        raise ValueError("Trainer state has no GRPO reward logs")
    zero_reward = sum(float(row["reward_std"]) == 0.0 for row in logs)
    zero_grad = sum(float(row.get("grad_norm", 0.0)) == 0.0 for row in logs)
    window = min(20, len(logs))
    first = logs[:window]
    last = logs[-window:]
    reward_mean_keys = sorted(
        {
            key
            for row in logs
            for key in row
            if key.startswith("rewards/") and key.endswith("/mean")
        }
    )
    reward_function_means = {
        key.removeprefix("rewards/").removesuffix("/mean"): round(
            mean(float(row[key]) for row in logs if key in row), 6
        )
        for key in reward_mean_keys
    }
    environment_reward_name = next(
        (
            name
            for name in (
                "priority_progress_reward",
                "balanced_progress_reward",
                "jira_environment_reward",
            )
            if name in reward_function_means
        ),
        None,
    )
    return {
        "logged_steps": len(logs),
        "zero_reward_std_steps": zero_reward,
        "zero_reward_std_rate": round(zero_reward / len(logs), 6),
        "zero_grad_steps": zero_grad,
        "zero_grad_rate": round(zero_grad / len(logs), 6),
        "environment_reward_name": environment_reward_name,
        "mean_environment_reward": (
            reward_function_means[environment_reward_name]
            if environment_reward_name is not None
            else None
        ),
        "reward_function_means": reward_function_means,
        "mean_entropy": round(mean(float(row.get("entropy", 0.0)) for row in logs), 6),
        "first_window_mean_completion_length": round(
            mean(float(row.get("completions/mean_length", 0.0)) for row in first), 6
        ),
        "last_window_mean_completion_length": round(
            mean(float(row.get("completions/mean_length", 0.0)) for row in last), 6
        ),
        "schema_reward_was_constant": (
            any("rewards/schema_reward/std" in row for row in logs)
            and all(
                float(row.get("rewards/schema_reward/std", 0.0)) == 0.0
                for row in logs
            )
        ),
    }


def compare(baseline: dict[str, Any], candidate: dict[str, Any]) -> dict[str, float]:
    """Calculate candidate-minus-baseline behavioral deltas."""

    keys = (
        "completion_rate",
        "mean_episode_return",
        "invalid_action_rate",
        "mean_steps",
        "productive_transition_rate",
        "dominant_action_rate",
        "same_action_repeat_rate",
    )
    return {
        key: round(float(candidate[key]) - float(baseline[key]), 6)
        for key in keys
    }


def classify_comparison(deltas: dict[str, float]) -> str:
    """Distinguish genuine improvement, exact saturation, and regression."""

    if all(value == 0.0 for value in deltas.values()):
        return "matched_baseline"
    safely_improved = (
        deltas["completion_rate"] >= 0.0
        and deltas["mean_episode_return"] > 0.0
        and deltas["productive_transition_rate"] >= 0.0
        and deltas["dominant_action_rate"] <= 0.0
        and deltas["same_action_repeat_rate"] <= 0.0
    )
    return "improved" if safely_improved else "regressed_or_mixed"


def render_markdown(report: dict[str, Any]) -> str:
    """Render a compact, human-auditable postmortem."""

    baseline = report["baseline"]
    candidate = report["candidate"]
    training = report.get("training_signal", {})
    deltas = report.get("candidate_minus_baseline", compare(baseline, candidate))
    outcome = classify_comparison(deltas)
    decision = {
        "improved": "The candidate passed the behavioral comparison gate. Preserve the audit and continue only with the next bounded experiment.",
        "matched_baseline": "The candidate exactly matched the baseline and added no measurable benefit. Keep the simpler baseline and do not scale training on this saturated benchmark.",
        "regressed_or_mixed": "The candidate failed to improve safely. Preserve it as an auditable negative result; do not scale or continue from it.",
    }[outcome]
    lines = [
        "# Policy Behavioral Audit",
        "",
        "## Outcome",
        "",
        "| Metric | Baseline | Candidate |",
        "| :--- | ---: | ---: |",
        f"| Completion rate | {baseline['completion_rate']:.3f} | {candidate['completion_rate']:.3f} |",
        f"| Mean episode return | {baseline['mean_episode_return']:.3f} | {candidate['mean_episode_return']:.3f} |",
        f"| Productive transition rate | {baseline['productive_transition_rate']:.3f} | {candidate['productive_transition_rate']:.3f} |",
        f"| Dominant action rate | {baseline['dominant_action_rate']:.3f} | {candidate['dominant_action_rate']:.3f} |",
        f"| Same-action repeat rate | {baseline['same_action_repeat_rate']:.3f} | {candidate['same_action_repeat_rate']:.3f} |",
        "",
        "## Collapse signature",
        "",
        f"- Baseline dominant action: `{baseline['dominant_action']}` ({baseline['dominant_action_rate']:.1%}).",
        f"- Candidate dominant action: `{candidate['dominant_action']}` ({candidate['dominant_action_rate']:.1%}).",
        f"- Candidate effects: `{json.dumps(candidate['effect_counts'], sort_keys=True)}`.",
    ]
    if training:
        lines.extend(
            [
                f"- Zero-reward-variance training steps: {training['zero_reward_std_steps']}/{training['logged_steps']} ({training['zero_reward_std_rate']:.1%}).",
                f"- Zero-gradient training steps: {training['zero_grad_steps']}/{training['logged_steps']} ({training['zero_grad_rate']:.1%}).",
                f"- Mean completion length fell from {training['first_window_mean_completion_length']:.2f} to {training['last_window_mean_completion_length']:.2f} tokens.",
            ]
        )
    lines.extend(
        [
            "",
            "## Decision",
            "",
            f"Outcome: `{outcome}`.",
            "",
            decision,
            "",
        ]
    )
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline-rollouts", required=True)
    parser.add_argument("--candidate-rollouts", required=True)
    parser.add_argument("--trainer-state")
    parser.add_argument("--output-dir", type=Path, default=Path("reports/grpo_v1"))
    args = parser.parse_args()

    report: dict[str, Any] = {
        "sources": {
            "baseline_rollouts": args.baseline_rollouts,
            "candidate_rollouts": args.candidate_rollouts,
            "trainer_state": args.trainer_state,
        },
        "baseline": summarize_rollouts(load_jsonl(args.baseline_rollouts)),
        "candidate": summarize_rollouts(load_jsonl(args.candidate_rollouts)),
    }
    report["candidate_minus_baseline"] = compare(report["baseline"], report["candidate"])
    if args.trainer_state:
        report["training_signal"] = summarize_trainer_state(load_json(args.trainer_state))

    args.output_dir.mkdir(parents=True, exist_ok=True)
    (args.output_dir / "audit.json").write_text(
        json.dumps(report, indent=2), encoding="utf-8"
    )
    (args.output_dir / "audit.md").write_text(render_markdown(report), encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
