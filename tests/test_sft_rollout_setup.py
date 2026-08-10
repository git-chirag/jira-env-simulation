"""Static and metric tests for the SFT environment rollout phase."""

import unittest
from pathlib import Path

from rollouts import EpisodeRollout, StepRecord
from server.jira_environment import JiraTaskEnvironment
from training.evaluate_sft_rollouts import aggregate_rollouts, load_config


ROOT = Path(__file__).resolve().parents[1]


def _rollout(task_id: str, completed: bool, reward: float, invalid: bool = False) -> EpisodeRollout:
    step = StepRecord(
        step=1,
        observation="state",
        action=None if invalid else {"action": "start_work", "ticket_id": 1},
        reward=reward,
        done=completed,
        valid_action=not invalid,
    )
    return EpisodeRollout(
        task_id=task_id,
        seed=2000,
        policy="test",
        steps=[step],
        completed=completed,
        truncated=not completed,
        total_reward=reward,
        mean_reward=reward,
        invalid_actions=int(invalid),
    )


class SFTRolloutSetupTests(unittest.TestCase):
    def test_config_uses_full_held_out_episode_set(self) -> None:
        config = load_config(ROOT / "training" / "sft_rollout_config.json")
        self.assertEqual(config["split"], "test")
        self.assertEqual(config["observation_mode"], "neutral")
        self.assertEqual(config["episodes_per_task"], 20)
        self.assertEqual(config["adapter_repo"], "chirag070901/jirarl-qwen3-0.6b-sft")

    def test_grpo_config_reuses_the_same_untouched_benchmark(self) -> None:
        sft = load_config(ROOT / "training" / "sft_rollout_config.json")
        grpo = load_config(ROOT / "training" / "grpo_rollout_config.json")
        for key in ("split", "observation_mode", "episodes_per_task", "seed"):
            self.assertEqual(grpo[key], sft[key])
        self.assertEqual(grpo["adapter_repo"], "chirag070901/jirarl-qwen3-0.6b-grpo")
        self.assertEqual(grpo["policy_name"], "qwen3_0.6b_grpo")
        self.assertNotEqual(grpo["upload_path"], sft["upload_path"])

    def test_neutral_observation_removes_recommendations(self) -> None:
        observation = JiraTaskEnvironment().reset(
            task_id="easy", seed=2000, observation_mode="neutral"
        )
        self.assertNotIn("Recommended focus", observation.text)
        self.assertNotIn("best next move", observation.text)
        self.assertNotIn("ready to close", observation.text)
        self.assertIn("status=open", observation.text)
        self.assertIn("assignee=none", observation.text)

    def test_episode_aggregation_keeps_behavioral_metrics_separate(self) -> None:
        result = aggregate_rollouts(
            [
                _rollout("easy", True, 0.9),
                _rollout("medium", False, 0.01, invalid=True),
                _rollout("hard", True, 0.7),
            ]
        )
        self.assertEqual(result["completion_rate"], 0.666667)
        self.assertEqual(result["mean_episode_return"], 0.536667)
        self.assertEqual(result["invalid_action_rate"], 0.333333)
        self.assertEqual(result["by_task"]["easy"]["completion_rate"], 1.0)
        self.assertEqual(result["by_task"]["medium"]["completion_rate"], 0.0)


if __name__ == "__main__":
    unittest.main()
