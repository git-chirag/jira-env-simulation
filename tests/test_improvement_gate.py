"""Tests for baseline-versus-candidate promotion criteria."""

import unittest

from training.check_improvement_gate import evaluate_improvement


def _summary(return_value: float, productive: float, dominant: float, repeat: float):
    return {
        "completion_rate": 0.1,
        "mean_episode_return": return_value,
        "invalid_action_rate": 0.0,
        "mean_steps": 5.0,
        "productive_transition_rate": productive,
        "dominant_action_rate": dominant,
        "same_action_repeat_rate": repeat,
    }


class ImprovementGateTests(unittest.TestCase):
    def test_rejects_v1_style_return_and_collapse_regression(self) -> None:
        result = evaluate_improvement(
            _summary(0.33, 0.06, 0.72, 0.95),
            _summary(0.15, 0.01, 1.0, 1.0),
        )
        self.assertFalse(result["passed"])
        self.assertEqual(result["outcome"], "regressed_or_mixed")

    def test_accepts_candidate_that_improves_without_collapsing(self) -> None:
        result = evaluate_improvement(
            _summary(0.33, 0.20, 0.70, 0.50),
            _summary(0.50, 0.35, 0.60, 0.30),
        )
        self.assertTrue(result["passed"])
        self.assertEqual(result["outcome"], "improved")

    def test_exact_match_is_not_promoted_but_is_not_called_a_regression(self) -> None:
        baseline = _summary(0.50, 1.0, 0.44, 0.18)
        result = evaluate_improvement(baseline, dict(baseline))
        self.assertFalse(result["passed"])
        self.assertEqual(result["outcome"], "matched_baseline")


if __name__ == "__main__":
    unittest.main()
