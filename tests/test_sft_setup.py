"""Static tests for the cloud SFT configuration and Colab notebook."""

import json
import unittest
from pathlib import Path

from training.sft import _to_prompt_completion, load_config


ROOT = Path(__file__).resolve().parents[1]


class SFTSetupTests(unittest.TestCase):
    def test_checked_in_config_is_complete(self) -> None:
        config = load_config(ROOT / "training" / "sft_config.json")
        self.assertEqual(config["base_model"], "Qwen/Qwen3-0.6B")
        self.assertEqual(config["dataset_repo"], "chirag070901/jira-agent-trajectories")
        self.assertEqual(config["output_repo"], "chirag070901/jirarl-qwen3-0.6b-sft")

    def test_prompt_completion_excludes_reward_and_metadata(self) -> None:
        row = {
            "messages": [
                {"role": "system", "content": "system"},
                {"role": "user", "content": "observation"},
                {"role": "assistant", "content": '{"action":"start_work","ticket_id":1}'},
            ],
            "reward": 0.5,
            "task_id": "easy",
        }
        converted = _to_prompt_completion(row)
        self.assertEqual([item["role"] for item in converted["prompt"]], ["system", "user"])
        self.assertEqual([item["role"] for item in converted["completion"]], ["assistant"])
        self.assertNotIn("reward", converted)

    def test_neutral_sft_rejects_guided_target_hints(self) -> None:
        example = {
            "messages": [
                {"role": "system", "content": "system"},
                {"role": "user", "content": "Recommended focus: Ticket #1"},
                {
                    "role": "assistant",
                    "content": '{"action":"start_work","ticket_id":1}',
                },
            ]
        }
        with self.assertRaisesRegex(ValueError, "leaked next-action hint"):
            _to_prompt_completion(example, require_neutral_observations=True)

    def test_colab_notebook_has_no_embedded_token(self) -> None:
        notebook_path = ROOT / "notebooks" / "phase2_sft_colab.ipynb"
        notebook = json.loads(notebook_path.read_text(encoding="utf-8"))
        source = "\n".join(
            line
            for cell in notebook["cells"]
            for line in cell.get("source", [])
        )
        self.assertEqual(notebook["nbformat"], 4)
        self.assertIn("userdata.get('HF_TOKEN')", source)
        self.assertNotIn("hf_", source)
        self.assertIn("training/sft.py", source)
        self.assertIn("!python -u training/sft.py", source)
        self.assertIn("shutil.rmtree(REPO_DIR)", source)
        self.assertTrue(all(not cell.get("outputs") for cell in notebook["cells"]))
        self.assertTrue(
            all(cell.get("execution_count") is None for cell in notebook["cells"] if cell["cell_type"] == "code")
        )

    def test_colab_training_uses_fp16_compatibility_path(self) -> None:
        source = (ROOT / "training" / "sft.py").read_text(encoding="utf-8")
        self.assertIn("compute_dtype = torch.float16", source)
        self.assertIn("fp16=True", source)
        self.assertIn("bf16=False", source)
        self.assertIn("parameter.data = parameter.data.float()", source)
        self.assertIn('set(trainable_dtypes) != {"float32"}', source)


if __name__ == "__main__":
    unittest.main()
