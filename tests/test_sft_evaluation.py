"""Unit tests for held-out SFT generation metrics and configuration."""

import json
import unittest
from pathlib import Path

from training.evaluate_sft import (
    aggregate_records,
    diagnostic_action,
    is_strict_json_object,
    load_config,
    score_prediction,
)


ROOT = Path(__file__).resolve().parents[1]


class SFTEvaluationTests(unittest.TestCase):
    def setUp(self) -> None:
        self.expected = {"action": "start_work", "ticket_id": 17}

    def test_checked_in_config_uses_full_untouched_test_split(self) -> None:
        config = load_config(ROOT / "training" / "sft_eval_config.json")
        self.assertEqual(config["split"], "test")
        self.assertEqual(config["max_examples"], 500)
        self.assertEqual(config["adapter_repo"], "chirag070901/jirarl-qwen3-0.6b-sft")

    def test_colab_notebook_is_clean_and_does_not_embed_a_token(self) -> None:
        notebook = json.loads(
            (ROOT / "notebooks" / "phase3_sft_evaluation_colab.ipynb").read_text(
                encoding="utf-8"
            )
        )
        source = "\n".join(
            line for cell in notebook["cells"] for line in cell.get("source", [])
        )
        self.assertEqual(notebook["nbformat"], 4)
        self.assertIn("userdata.get('HF_TOKEN')", source)
        self.assertIn("python -u -m training.evaluate_sft", source)
        self.assertIn("python -u -m training.evaluate_sft_rollouts", source)
        self.assertNotIn("hf_", source)
        self.assertTrue(all(not cell.get("outputs") for cell in notebook["cells"]))
        self.assertTrue(
            all(
                cell.get("execution_count") is None
                for cell in notebook["cells"]
                if cell["cell_type"] == "code"
            )
        )

    def test_exact_prediction_passes_every_metric(self) -> None:
        score = score_prediction('{"action":"start_work","ticket_id":17}', self.expected)
        self.assertTrue(
            all(
                score[key]
                for key in (
                    "strict_json",
                    "schema_valid",
                    "semantic_action_correct",
                    "semantic_ticket_correct",
                    "semantic_core_correct",
                    "normalized_action_match",
                )
            )
        )

    def test_code_fence_is_schema_valid_but_not_strict_json(self) -> None:
        text = '```json\n{"action":"start_work","ticket_id":17}\n```'
        score = score_prediction(text, self.expected)
        self.assertFalse(is_strict_json_object(text))
        self.assertTrue(score["schema_valid"])
        self.assertTrue(score["normalized_action_match"])

    def test_wrong_ticket_can_still_have_correct_action_name(self) -> None:
        score = score_prediction('{"action":"start_work","ticket_id":18}', self.expected)
        self.assertTrue(score["semantic_action_correct"])
        self.assertFalse(score["semantic_ticket_correct"])
        self.assertFalse(score["semantic_core_correct"])
        self.assertFalse(score["normalized_action_match"])

    def test_string_ticket_id_is_semantically_visible_but_schema_invalid(self) -> None:
        text = '{"action":"start_work","ticket_id":"17"}'
        score = score_prediction(text, self.expected)
        self.assertFalse(score["schema_valid"])
        self.assertTrue(score["semantic_action_correct"])
        self.assertTrue(score["semantic_ticket_correct"])
        self.assertEqual(diagnostic_action(text), self.expected)

    def test_aggregate_reports_overall_and_task_rates(self) -> None:
        records = [
            {
                "task_id": "easy",
                **score_prediction('{"action":"start_work","ticket_id":17}', self.expected),
            },
            {"task_id": "hard", **score_prediction("not json", self.expected)},
        ]
        result = aggregate_records(records)
        self.assertEqual(result["examples"], 2)
        self.assertEqual(result["schema_valid_rate"], 0.5)
        self.assertEqual(result["normalized_action_match_rate"], 0.5)
        self.assertEqual(result["by_task"]["easy"]["normalized_action_match_rate"], 1.0)
        self.assertEqual(result["by_task"]["hard"]["normalized_action_match_rate"], 0.0)


if __name__ == "__main__":
    unittest.main()
