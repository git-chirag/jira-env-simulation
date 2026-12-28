"""Tests for mistake-state collection, the variation check, and validation."""

import json
import tempfile
import unittest
from pathlib import Path

from experiment_splits import SPLIT_RANGES
from policies import build_action_payload, choose_rule_based_action
from server.jira_environment import JiraTaskEnvironment
from training.evaluate_recovery import (
    compare_episodes,
    decide,
    run_episodes,
    validation_starts,
)
from training.failure_states import (
    check_reward_variation,
    collect,
    generate_candidate_states,
    load_training_states,
    make_row,
    probe_states,
)
from training.grpo import (
    GroupRecorder,
    balanced_progress_reward,
    build_prompt_rows,
    load_config,
    priority_progress_reward,
    reconstruct_environment,
)


ROOT = Path(__file__).resolve().parents[1]
CONFIG_PATH = ROOT / "training" / "grpo_v3_config.json"


def expert_text(prompt) -> str:
    return json.dumps(choose_rule_based_action(prompt[-1]["content"]))


class ExpertSampler:
    """A policy that is always right, like SFT on the expert's own path."""

    def greedy(self, prompts):
        return [expert_text(prompt) for prompt in prompts]

    def sample(self, prompts, count, seed):
        del seed
        return [[expert_text(prompt)] * count for prompt in prompts]


class UncertainSampler(ExpertSampler):
    """Greedily wrong, but half of its samples are right."""

    def greedy(self, prompts):
        return ["not json"] * len(prompts)

    def sample(self, prompts, count, seed):
        del seed
        return [
            [expert_text(prompt) if i % 2 else "not json" for i in range(count)]
            for prompt in prompts
        ]


class StuckSampler(ExpertSampler):
    """Always emits the same wrong answer."""

    def greedy(self, prompts):
        return ["not json"] * len(prompts)

    def sample(self, prompts, count, seed):
        del seed
        return [["not json"] * count for _ in prompts]


class FailureStateTests(unittest.TestCase):
    def setUp(self) -> None:
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.config = load_config(CONFIG_PATH)
        self.config.update(
            train_episodes_per_task=8,
            validation_episodes_per_task=5,
            min_training_states=8,
            states_path=str(Path(folder.name) / "states.jsonl"),
        )

    def candidates(self, split="train", episodes=8):
        return generate_candidate_states(
            split, episodes, states_per_episode=3, detour_probability=0.4, seed=42
        )

    def test_expert_path_gives_a_perfect_policy_no_reward_variation(self) -> None:
        """Reproduces the GRPO-v2 failure without a model."""

        rows = [
            {**row, "prefix_actions": None} for row in build_prompt_rows("train", 2)
        ]
        records = probe_states(rows, ExpertSampler(), samples=4, seed=1)
        self.assertEqual({r["outcome"] for r in records}, {"right_without_variation"})

    def test_candidates_are_reproducible_off_path_and_solvable(self) -> None:
        rows = self.candidates()
        self.assertEqual(rows, self.candidates())
        expert_prompts = {json.dumps(row["prompt"]) for row in build_prompt_rows("train", 8)}
        off_path = [row for row in rows if json.dumps(row["prompt"]) not in expert_prompts]
        self.assertGreater(len(off_path) / len(rows), 0.95)
        for row in rows:
            self.assertIn(row["seed"], SPLIT_RANGES["train"])
            env = reconstruct_environment(
                row["task_id"], row["seed"], row["state_step"],
                prefix_actions=row["prefix_actions"],
            )
            self.assertEqual(env._build_observation(), row["prompt"][-1]["content"])
        episodes = run_episodes(rows, ExpertSampler())
        self.assertTrue(all(episode["completed"] for episode in episodes))

    def test_all_rewards_score_the_state_the_prefix_reaches(self) -> None:
        env = JiraTaskEnvironment()
        env.reset(task_id="medium", seed=0, observation_mode="neutral")
        other = next(t for t in env._tickets if t.status == "in_progress")
        row = make_row("medium", 0, [build_action_payload("resolve_ticket", other.id)], "test")
        again = json.dumps(build_action_payload("resolve_ticket", other.id))
        columns = {
            key: [row[key]] for key in ("task_id", "seed", "state_step", "prefix_actions")
        }
        for reward in (priority_progress_reward, balanced_progress_reward):
            self.assertEqual(reward([again], **columns), [0.0])

    def test_priority_reward_ignores_the_unstated_tie_break(self) -> None:
        env = JiraTaskEnvironment()
        env.reset(task_id="medium", seed=0, observation_mode="neutral")
        high = env._select_focus_ticket()
        prefix = [
            build_action_payload(name, high.id)
            for name in ("assign_ticket", "start_work", "resolve_ticket")
        ]
        tied = [t.id for t in env._tickets if t.status == "in_progress"]
        row = make_row("medium", 0, prefix, "test")
        texts = [json.dumps(build_action_payload("resolve_ticket", i)) for i in tied]
        columns = {
            key: [row[key]] * len(tied)
            for key in ("task_id", "seed", "state_step", "prefix_actions")
        }
        self.assertEqual(priority_progress_reward(texts, **columns), [1.0] * len(tied))
        self.assertEqual(set(balanced_progress_reward(texts, **columns)), {0.5, 1.0})
        first = {**columns, "state_step": [0] * len(tied), "prefix_actions": ["[]"] * len(tied)}
        self.assertEqual(priority_progress_reward(texts, **first), [0.5] * len(tied))

    def test_collection_keeps_varied_states_and_check_passes(self) -> None:
        report = collect(self.config, UncertainSampler())
        self.assertGreater(report["selected_states"], 0)
        self.assertEqual(set(report["selected_outcomes"]), {"wrong_with_variation"})
        rows = load_training_states(Path(self.config["states_path"]), self.config)
        self.assertTrue(check_reward_variation(rows, UncertainSampler(), self.config)["passed"])
        failed = check_reward_variation(rows, ExpertSampler(), self.config)
        self.assertFalse(failed["passed"])
        self.assertEqual(failed["variation_rate"], 0.0)

    def test_policies_without_variation_yield_no_training_states(self) -> None:
        for sampler in (ExpertSampler(), StuckSampler()):
            self.assertEqual(collect(self.config, sampler)["selected_states"], 0)
            with self.assertRaisesRegex(RuntimeError, "nothing for GRPO"):
                load_training_states(Path(self.config["states_path"]), self.config)

    def test_loading_rejects_edits_and_other_policies(self) -> None:
        collect(self.config, UncertainSampler())
        path = Path(self.config["states_path"])
        with self.assertRaisesRegex(RuntimeError, "different starting policy"):
            load_training_states(path, {**self.config, "sft_adapter_repo": "other"})
        path.write_text(path.read_text(encoding="utf-8") + "\n", encoding="utf-8")
        with self.assertRaisesRegex(RuntimeError, "do not match"):
            load_training_states(path, self.config)

    def test_config_rejects_a_weak_variation_threshold(self) -> None:
        raw = json.loads(CONFIG_PATH.read_text(encoding="utf-8"))
        path = Path(self.config["states_path"]).with_name("config.json")
        path.write_text(json.dumps({**raw, "min_reward_variation_rate": 0.1}), encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "min_reward_variation_rate"):
            load_config(path)

    def test_group_recorder_counts_and_logs_groups(self) -> None:
        def reward(completions, **kwargs):
            del kwargs
            return [float(len(text)) for text in completions]

        log = Path(self.config["states_path"]).with_name("groups.jsonl")
        recorder = GroupRecorder(reward, 2, log)
        columns = {"task_id": ["easy"] * 6, "seed": [0] * 6, "state_step": [0] * 6}
        recorder(["a", "bb", "a", "a", "a", "a"], **columns)
        self.assertEqual((recorder.groups, recorder.varied_groups), (3, 1))
        self.assertEqual(recorder.consecutive_zero_variance, 2)
        self.assertEqual(len(log.read_text(encoding="utf-8").splitlines()), 3)

    def test_validation_uses_validation_seeds_and_needs_a_real_gain(self) -> None:
        starts = validation_starts(self.config)
        for rows in starts.values():
            self.assertTrue(all(row["seed"] in SPLIT_RANGES["validation"] for row in rows))
        good = {name: run_episodes(rows, ExpertSampler()) for name, rows in starts.items()}
        bad = {name: run_episodes(rows, StuckSampler()) for name, rows in starts.items()}

        def verdict(before, after):
            return decide(
                {name: compare_episodes(before[name], after[name]) for name in starts}
            )["beats_sft"]

        self.assertTrue(verdict(bad, good))
        self.assertFalse(verdict(good, good))
        self.assertFalse(verdict(good, bad))


if __name__ == "__main__":
    unittest.main()
