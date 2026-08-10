"""Fail fast when a rollout is too weak or collapsed for the next phase."""

from __future__ import annotations

import argparse
import json

from training.analyze_rollouts import load_jsonl, summarize_rollouts


def evaluate_gate(
    summary: dict,
    *,
    min_completion_rate: float,
    min_productive_transition_rate: float,
    max_dominant_action_rate: float,
    max_same_action_repeat_rate: float,
) -> dict:
    """Evaluate explicit go/no-go criteria and return every failed condition."""

    checks = {
        "completion_rate": summary["completion_rate"] >= min_completion_rate,
        "productive_transition_rate": (
            summary["productive_transition_rate"] >= min_productive_transition_rate
        ),
        "dominant_action_rate": summary["dominant_action_rate"] <= max_dominant_action_rate,
        "same_action_repeat_rate": (
            summary["same_action_repeat_rate"] <= max_same_action_repeat_rate
        ),
    }
    return {
        "passed": all(checks.values()),
        "checks": checks,
        "summary": summary,
        "thresholds": {
            "min_completion_rate": min_completion_rate,
            "min_productive_transition_rate": min_productive_transition_rate,
            "max_dominant_action_rate": max_dominant_action_rate,
            "max_same_action_repeat_rate": max_same_action_repeat_rate,
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rollouts", required=True)
    parser.add_argument("--min-completion-rate", type=float, default=0.05)
    parser.add_argument("--min-productive-transition-rate", type=float, default=0.20)
    parser.add_argument("--max-dominant-action-rate", type=float, default=0.80)
    parser.add_argument("--max-same-action-repeat-rate", type=float, default=0.80)
    args = parser.parse_args()
    result = evaluate_gate(
        summarize_rollouts(load_jsonl(args.rollouts)),
        min_completion_rate=args.min_completion_rate,
        min_productive_transition_rate=args.min_productive_transition_rate,
        max_dominant_action_rate=args.max_dominant_action_rate,
        max_same_action_repeat_rate=args.max_same_action_repeat_rate,
    )
    print(json.dumps(result, indent=2))
    if not result["passed"]:
        raise SystemExit(2)


if __name__ == "__main__":
    main()
