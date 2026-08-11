"""Require a candidate policy to beat its baseline before scaling training."""

from __future__ import annotations

import argparse
import json

from training.analyze_rollouts import (
    classify_comparison,
    compare,
    load_jsonl,
    summarize_rollouts,
)


def evaluate_improvement(baseline: dict, candidate: dict) -> dict:
    """Reject regressions in completion, return, progress, or action collapse."""

    deltas = compare(baseline, candidate)
    checks = {
        "completion_not_worse": deltas["completion_rate"] >= 0.0,
        "return_improved": deltas["mean_episode_return"] > 0.0,
        "productive_transition_rate_not_worse": (
            deltas["productive_transition_rate"] >= 0.0
        ),
        "dominant_action_rate_not_worse": deltas["dominant_action_rate"] <= 0.0,
        "repeat_rate_not_worse": deltas["same_action_repeat_rate"] <= 0.0,
    }
    return {
        "passed": all(checks.values()),
        "outcome": classify_comparison(deltas),
        "checks": checks,
        "candidate_minus_baseline": deltas,
        "baseline": baseline,
        "candidate": candidate,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline-rollouts", required=True)
    parser.add_argument("--candidate-rollouts", required=True)
    args = parser.parse_args()
    result = evaluate_improvement(
        summarize_rollouts(load_jsonl(args.baseline_rollouts)),
        summarize_rollouts(load_jsonl(args.candidate_rollouts)),
    )
    print(json.dumps(result, indent=2))
    if not result["passed"]:
        raise SystemExit(2)


if __name__ == "__main__":
    main()
