"""Tests for recovery go/no-go criteria."""

import unittest

from training.check_rollout_gate import evaluate_gate


class RolloutGateTests(unittest.TestCase):
    def test_rejects_collapsed_policy(self) -> None:
        result = evaluate_gate(
            {
                "completion_rate": 0.0,
                "productive_transition_rate": 0.01,
                "dominant_action_rate": 1.0,
                "same_action_repeat_rate": 1.0,
            },
            min_completion_rate=0.05,
            min_productive_transition_rate=0.20,
            max_dominant_action_rate=0.80,
            max_same_action_repeat_rate=0.80,
        )
        self.assertFalse(result["passed"])
        self.assertTrue(all(not passed for passed in result["checks"].values()))

    def test_accepts_policy_that_meets_every_threshold(self) -> None:
        result = evaluate_gate(
            {
                "completion_rate": 0.25,
                "productive_transition_rate": 0.5,
                "dominant_action_rate": 0.6,
                "same_action_repeat_rate": 0.2,
            },
            min_completion_rate=0.05,
            min_productive_transition_rate=0.20,
            max_dominant_action_rate=0.80,
            max_same_action_repeat_rate=0.80,
        )
        self.assertTrue(result["passed"])


if __name__ == "__main__":
    unittest.main()
