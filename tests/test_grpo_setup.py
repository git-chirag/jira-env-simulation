"""Fast tests for neutral prompt construction and environment-backed rewards."""

import json
import unittest
from pathlib import Path

from server.jira_environment import JiraTaskEnvironment
from training.grpo import (
    _ensure_trl_model_compatibility,
    balanced_progress_reward,
    build_prompt_rows,
    expert_action_for_environment,
    filter_prompt_rows_by_length,
    jira_environment_reward,
    load_config,
    schema_reward,
)


ROOT = Path(__file__).resolve().parents[1]


class GRPOSetupTests(unittest.TestCase):
    def test_prompt_length_filter_removes_only_overlong_rows(self) -> None:
        class Tokenizer:
            def apply_chat_template(self, messages, **kwargs):
                del kwargs
                return list(range(len(messages[-1]["content"])))

        rows = [
            {"prompt": [{"role": "user", "content": "short"}]},
            {"prompt": [{"role": "user", "content": "much too long"}]},
        ]
        self.assertEqual(filter_prompt_rows_by_length(rows, Tokenizer(), 5), rows[:1])

    def test_trl_model_compatibility_adds_warning_registry(self) -> None:
        class ModelWithoutRegistry:
            pass

        model = ModelWithoutRegistry()
        _ensure_trl_model_compatibility(model)
        self.assertEqual(model.warnings_issued, {})

    def test_config_has_valid_group_size_and_neutral_training(self) -> None:
        config = load_config(ROOT / "training" / "grpo_config.json")
        effective = config["per_device_train_batch_size"] * config["gradient_accumulation_steps"]
        self.assertEqual(effective % config["num_generations"], 0)
        self.assertEqual(config["observation_mode"], "neutral")
        self.assertEqual(config["train_split"], "train")

    def test_v2_canary_is_bounded_and_uses_balanced_progress(self) -> None:
        config = load_config(ROOT / "training" / "grpo_v2_canary_config.json")
        self.assertEqual(config["max_steps"], 20)
        self.assertEqual(config["reward_mode"], "balanced_progress")
        self.assertEqual(config["schema_reward_weight"], 0.0)
        self.assertLess(config["learning_rate"], 0.00001)
        self.assertLessEqual(config["quality_gate_max_zero_reward_std_rate"], 0.5)

    def test_prompt_rows_have_no_expert_target_or_guidance(self) -> None:
        rows = build_prompt_rows("train", episodes_per_task=1)
        self.assertEqual(len(rows), 25)
        self.assertEqual(set(rows[0]), {"prompt", "task_id", "seed", "state_step"})
        prompt_text = json.dumps(rows)
        self.assertNotIn("Recommended focus", prompt_text)
        self.assertNotIn('"role": "assistant"', prompt_text)

    def test_environment_reward_prefers_expert_action(self) -> None:
        env = JiraTaskEnvironment()
        observation = env.reset(task_id="easy", seed=0, observation_mode="neutral")
        completion = json.dumps(expert_action_for_environment(env), separators=(",", ":"))
        good = jira_environment_reward(
            [completion], task_id=["easy"], seed=[0], state_step=[0]
        )[0]
        invalid = jira_environment_reward(
            ["not json"], task_id=["easy"], seed=[0], state_step=[0]
        )[0]
        self.assertGreater(good, invalid)
        self.assertEqual(invalid, 0.01)

    def test_balanced_reward_treats_all_productive_stages_equally(self) -> None:
        rewards = []
        for state_step, completion in enumerate(
            [
                '{"action":"assign_ticket","ticket_id":964,"assignee":"agent"}',
                '{"action":"start_work","ticket_id":964}',
                '{"action":"resolve_ticket","ticket_id":964}',
            ]
        ):
            env = JiraTaskEnvironment()
            env.reset(task_id="easy", seed=0, observation_mode="neutral")
            ticket_id = env._select_focus_ticket().id
            completion = completion.replace("964", str(ticket_id))
            rewards.extend(
                balanced_progress_reward(
                    [completion],
                    task_id=["easy"],
                    seed=[0],
                    state_step=[state_step],
                )
            )
        self.assertEqual(rewards, [1.0, 1.0, 1.0])

    def test_schema_reward_is_independent(self) -> None:
        rewards = schema_reward(
            ['{"action":"start_work","ticket_id":1}', "not json"]
        )
        self.assertEqual(rewards, [1.0, 0.0])

    def test_colab_notebook_has_smoke_full_and_resume_paths(self) -> None:
        notebook = json.loads(
            (ROOT / "notebooks" / "phase4_grpo_colab.ipynb").read_text(encoding="utf-8")
        )
        source = "\n".join(
            line for cell in notebook["cells"] for line in cell.get("source", [])
        )
        self.assertIn("--max-steps 5", source)
        self.assertIn("--no-push", source)
        self.assertIn("--resume-from-hub", source)
        self.assertIn("userdata.get('HF_TOKEN')", source)
        self.assertNotIn("hf_", source)
        self.assertTrue(all(not cell.get("outputs") for cell in notebook["cells"]))

    def test_grpo_does_not_use_removed_transformers_argument(self) -> None:
        source = (ROOT / "training" / "grpo.py").read_text(encoding="utf-8")
        self.assertNotIn("overwrite_output_dir=", source)
        self.assertNotIn('max_prompt_length=int(config["max_prompt_length"])', source)
        self.assertIn("fp16=False", source)
        self.assertIn('report_to="none"', source)

    def test_training_dependencies_exclude_transformers_v5(self) -> None:
        requirements = (ROOT / "requirements-training.txt").read_text(encoding="utf-8")
        self.assertIn("transformers>=4.56.1,<5", requirements)
        self.assertIn("huggingface_hub>=0.34.0,<1", requirements)


if __name__ == "__main__":
    unittest.main()
