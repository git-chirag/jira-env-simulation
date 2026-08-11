"""Tests for behavioral and training-signal postmortem metrics."""

import unittest

from training.analyze_rollouts import (
    classify_comparison,
    render_markdown,
    summarize_rollouts,
    summarize_trainer_state,
)


class RolloutAnalysisTests(unittest.TestCase):
    def test_detects_single_action_no_progress_collapse(self) -> None:
        episode = {
            "completed": False,
            "total_reward": 0.02,
            "invalid_actions": 0,
            "steps": [
                {
                    "action": {"action": "resolve_ticket"},
                    "reward": 0.01,
                    "info": {
                        "action_effect": "resolve_failed_unassigned",
                        "selected_recommended_ticket": True,
                    },
                },
                {
                    "action": {"action": "resolve_ticket"},
                    "reward": 0.01,
                    "info": {
                        "action_effect": "resolve_failed_unassigned",
                        "selected_recommended_ticket": True,
                    },
                },
            ],
        }
        summary = summarize_rollouts([episode])
        self.assertEqual(summary["dominant_action_rate"], 1.0)
        self.assertEqual(summary["same_action_repeat_rate"], 1.0)
        self.assertEqual(summary["productive_transition_rate"], 0.0)

    def test_detects_zero_variance_training_groups(self) -> None:
        state = {
            "log_history": [
                {"reward_std": 0.0, "grad_norm": 0.0, "completions/mean_length": 20},
                {"reward_std": 0.2, "grad_norm": 0.4, "completions/mean_length": 14},
            ]
        }
        summary = summarize_trainer_state(state)
        self.assertEqual(summary["zero_reward_std_rate"], 0.5)
        self.assertEqual(summary["zero_grad_rate"], 0.5)

    def test_reads_balanced_progress_reward_name(self) -> None:
        state = {
            "log_history": [
                {
                    "reward_std": 0.0,
                    "grad_norm": 0.0,
                    "rewards/balanced_progress_reward/mean": 1.0,
                }
            ]
        }
        summary = summarize_trainer_state(state)
        self.assertEqual(summary["environment_reward_name"], "balanced_progress_reward")
        self.assertEqual(summary["mean_environment_reward"], 1.0)

    def test_report_decision_reflects_candidate_regression(self) -> None:
        baseline = {
            "completion_rate": 0.0,
            "mean_episode_return": 0.3,
            "invalid_action_rate": 0.0,
            "mean_steps": 4.0,
            "productive_transition_rate": 0.2,
            "dominant_action_rate": 0.7,
            "same_action_repeat_rate": 0.7,
            "dominant_action": "assign_ticket",
            "effect_counts": {},
        }
        candidate = {
            **baseline,
            "mean_episode_return": 0.1,
            "productive_transition_rate": 0.0,
            "dominant_action_rate": 1.0,
            "same_action_repeat_rate": 1.0,
            "dominant_action": "resolve_ticket",
        }
        report = render_markdown({"baseline": baseline, "candidate": candidate})
        self.assertIn("failed to improve safely", report)
        self.assertIn("| Baseline | Candidate |", report)

    def test_exact_match_is_reported_as_saturation_not_regression(self) -> None:
        deltas = {
            "completion_rate": 0.0,
            "mean_episode_return": 0.0,
            "invalid_action_rate": 0.0,
            "mean_steps": 0.0,
            "productive_transition_rate": 0.0,
            "dominant_action_rate": 0.0,
            "same_action_repeat_rate": 0.0,
        }
        self.assertEqual(classify_comparison(deltas), "matched_baseline")


if __name__ == "__main__":
    unittest.main()
