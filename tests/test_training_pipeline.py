"""Regression tests for data splits, honest scoring, and SFT serialization."""

import json
import tempfile
import unittest
from pathlib import Path

from experiment_splits import seeds_for_split
from policies import PolicyDecision, RuleBasedPolicy, normalize_action
from prepare_training_data import generate_split
from rollouts import collect_episode
from validate_training_data import validate_dataset


class InvalidPolicy:
    """Test double representing a model that never emits parseable JSON."""

    name = "invalid"

    def decide(self, observation, history):
        del observation, history
        return PolicyDecision(None, raw_response="not json", error="invalid_action_schema")


class TrainingPipelineTests(unittest.TestCase):
    def test_splits_do_not_overlap(self) -> None:
        train = set(seeds_for_split("train"))
        validation = set(seeds_for_split("validation"))
        test = set(seeds_for_split("test"))
        self.assertFalse(train & validation)
        self.assertFalse(train & test)
        self.assertFalse(validation & test)

    def test_rule_policy_completes_in_process_rollout(self) -> None:
        rollout = collect_episode(RuleBasedPolicy(), "hard", seed=42)
        self.assertTrue(rollout.completed)
        self.assertEqual(rollout.invalid_actions, 0)
        self.assertTrue(all(step.action is not None for step in rollout.steps))

    def test_rule_policy_completes_neutral_rollout_without_hints(self) -> None:
        rollout = collect_episode(
            RuleBasedPolicy(), "hard", seed=42, observation_mode="neutral"
        )
        self.assertTrue(rollout.completed)
        self.assertEqual(rollout.invalid_actions, 0)
        self.assertNotIn("Recommended focus", rollout.steps[0].observation)

    def test_invalid_output_is_scored_without_expert_fallback(self) -> None:
        rollout = collect_episode(InvalidPolicy(), "easy", seed=42)
        self.assertFalse(rollout.completed)
        self.assertEqual(rollout.invalid_actions, len(rollout.steps))
        self.assertTrue(all(step.reward == 0.01 for step in rollout.steps))
        self.assertTrue(all(not step.used_fallback for step in rollout.steps))

    def test_normalizer_rejects_missing_action_specific_fields(self) -> None:
        self.assertIsNone(normalize_action('{"action":"assign_ticket","ticket_id":1}'))
        self.assertIsNone(
            normalize_action('{"action":"change_priority","ticket_id":1,"priority":"high"}')
        )

    def test_training_data_is_chat_jsonl(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            summary = generate_split(Path(directory), "train", episodes_per_task=1)
            rows = [
                json.loads(line)
                for line in (Path(directory) / "train.jsonl").read_text(encoding="utf-8").splitlines()
            ]
        self.assertEqual(summary["episodes"], 3)
        self.assertEqual(summary["completed_episodes"], 3)
        self.assertTrue(rows)
        self.assertEqual([message["role"] for message in rows[0]["messages"]], ["system", "user", "assistant"])
        self.assertIsInstance(json.loads(rows[0]["messages"][2]["content"]), dict)
        self.assertNotIn('Example: {"action":', rows[0]["messages"][1]["content"])
        self.assertNotIn("Recommended focus", rows[0]["messages"][1]["content"])

    def test_generated_dataset_passes_validation(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            data_dir = Path(directory)
            for split in ("train", "validation", "test"):
                generate_split(data_dir, split, episodes_per_task=1)
            statistics = validate_dataset(data_dir)
        self.assertEqual(statistics["validation_status"], "passed")
        self.assertEqual(statistics["total_episodes"], 9)
        self.assertTrue(statistics["total_rows"] > 9)


if __name__ == "__main__":
    unittest.main()
