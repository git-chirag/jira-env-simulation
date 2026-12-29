"""Tests for mistake-state collection, the training gates, and validation."""

import json
import tempfile
import unittest
from pathlib import Path

from policies import PolicyDecision, build_action_payload
from rollouts import collect_episode
from server.jira_environment import JiraTaskEnvironment
from tasks.varied_scenarios import build_varied_scenario, varied_seeds
from training import evaluate_grpo
from training.failure_states import (
    FIRST_TRAIN_SEED,
    check_reward_variation,
    collect,
    load_training_states,
    probe_states,
    visit_states,
)
from training.grpo import (
    GroupRecorder,
    balanced_progress_reward,
    expert_action_for_environment,
    journey_environment,
    load_config,
    priority_progress_reward,
    reconstruct_environment,
)
from training.varied_journeys import VariedJiraEnvironment


ROOT = Path(__file__).resolve().parents[1]
CONFIG_PATH = ROOT / "training" / "grpo_v3_config.json"
SEEDS = range(FIRST_TRAIN_SEED, FIRST_TRAIN_SEED + 6)


class ExpertSampler:
    """Always right. Learns the answers by replaying journeys, not by parsing."""

    def __init__(self) -> None:
        self.answers = {}

    def answer(self, prompt) -> str:
        text = prompt[-1]["content"]
        if text not in self.answers:
            self.answers[text] = self._solve(text)
        return self.answers[text]

    def _solve(self, text) -> str:
        raise KeyError("Unknown prompt")

    def learn(self, row) -> None:
        env = reconstruct_environment(
            row["task_id"], row["seed"], row["state_step"], prefix_actions=row["prefix_actions"]
        )
        self.answers[row["prompt"][-1]["content"]] = json.dumps(expert_action_for_environment(env))

    def greedy(self, prompts):
        return [self.answer(prompt) for prompt in prompts]

    def sample(self, prompts, count, seed):
        del seed
        return [[self.answer(prompt)] * count for prompt in prompts]


class StuckSampler:
    """Always emits the same rejected action."""

    text = '{"action":"start_work","ticket_id":1}'

    def greedy(self, prompts):
        return [self.text] * len(prompts)

    def sample(self, prompts, count, seed):
        del seed
        return [[self.text] * count for _ in prompts]


class UncertainSampler(StuckSampler):
    """Greedily stuck, but half of its samples are right."""

    def __init__(self, rows) -> None:
        self.expert = ExpertSampler()
        for row in rows:
            self.expert.learn(row)

    def sample(self, prompts, count, seed):
        del seed
        return [
            [self.expert.answer(prompt) if i % 2 else self.text for i in range(count)]
            for prompt in prompts
        ]


class FailureStateTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.rows = visit_states(SEEDS, StuckSampler(), max_mistakes_in_a_row=3)
        cls.uncertain = UncertainSampler(cls.rows)

    def setUp(self) -> None:
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.config = load_config(CONFIG_PATH)
        self.config.update(
            train_journeys=len(SEEDS),
            min_training_states=8,
            states_path=str(Path(folder.name) / "states.jsonl"),
        )

    def test_visits_follow_the_policy_and_the_expert_breaks_long_runs(self) -> None:
        self.assertEqual(
            {row["source"] for row in self.rows}, {f"after_{n}_mistakes" for n in range(4)}
        )
        for row in self.rows:
            self.assertEqual(row["greedy_reward"], 0.0)
            env = reconstruct_environment(
                row["task_id"], row["seed"], row["state_step"],
                prefix_actions=row["prefix_actions"],
            )
            self.assertEqual(env._build_observation(), row["prompt"][-1]["content"])
        accepted = [
            action
            for row in self.rows
            for action in json.loads(row["prefix_actions"])
            if action["ticket_id"] != 1
        ]
        self.assertTrue(accepted)

    def test_a_perfect_policy_gives_no_reward_variation(self) -> None:
        records = probe_states(self.rows, self.uncertain.expert, samples=4, seed=1)
        self.assertTrue(all(record["outcome"].endswith("_without_variation") for record in records))

    def test_all_rewards_score_the_state_the_prefix_reaches(self) -> None:
        env = JiraTaskEnvironment()
        env.reset(task_id="medium", seed=0, observation_mode="neutral")
        other = next(t for t in env._tickets if t.status == "in_progress")
        action = build_action_payload("resolve_ticket", other.id)
        columns = {
            "task_id": ["medium"], "seed": [0], "state_step": [1],
            "prefix_actions": [json.dumps([action])],
        }
        for reward in (priority_progress_reward, balanced_progress_reward):
            self.assertEqual(reward([json.dumps(action)], **columns), [0.0])

    def test_priority_reward_ignores_the_unstated_tie_break(self) -> None:
        env = JiraTaskEnvironment()
        env.reset(task_id="medium", seed=0, observation_mode="neutral")
        high = env._select_focus_ticket()
        prefix = [
            build_action_payload(name, high.id)
            for name in ("assign_ticket", "start_work", "resolve_ticket")
        ]
        tied = [t.id for t in env._tickets if t.status == "in_progress"]
        texts = [json.dumps(build_action_payload("resolve_ticket", i)) for i in tied]
        base = {"task_id": ["medium"] * len(tied), "seed": [0] * len(tied)}
        after = {
            **base, "state_step": [3] * len(tied), "prefix_actions": [json.dumps(prefix)] * len(tied)
        }
        self.assertEqual(priority_progress_reward(texts, **after), [1.0] * len(tied))
        self.assertEqual(set(balanced_progress_reward(texts, **after)), {0.5, 1.0})
        before = {**base, "state_step": [0] * len(tied), "prefix_actions": ["[]"] * len(tied)}
        self.assertEqual(priority_progress_reward(texts, **before), [0.5] * len(tied))

    def test_priority_reward_uses_the_priority_the_prompt_shows(self) -> None:
        env = JiraTaskEnvironment()
        env.reset(task_id="medium", seed=0, observation_mode="neutral")
        high = env._select_focus_ticket()
        other = next(t for t in env._tickets if t.status == "in_progress")
        change = {
            "action": "change_priority", "ticket_id": high.id, "priority": "low", "reason": "x"
        }
        text = json.dumps(build_action_payload("resolve_ticket", other.id))
        columns = {"task_id": ["medium"], "seed": [0], "state_step": [1],
                   "prefix_actions": [json.dumps([change])]}
        self.assertEqual(priority_progress_reward([text], **columns), [1.0])

    def test_collection_keeps_varied_states_and_check_passes(self) -> None:
        report = collect(self.config, self.uncertain)
        self.assertEqual(report["greedy_error_rate"], 1.0)
        self.assertEqual(set(report["selected_outcomes"]), {"wrong_with_variation"})
        rows = load_training_states(Path(self.config["states_path"]), self.config)
        per_journey = [sum(row["seed"] == seed for row in rows) for seed in SEEDS]
        self.assertLessEqual(max(per_journey), self.config["max_states_per_journey"])
        self.assertTrue(check_reward_variation(rows, self.uncertain, self.config)["passed"])
        failed = check_reward_variation(rows, StuckSampler(), self.config)
        self.assertFalse(failed["passed"])
        self.assertEqual(failed["variation_rate"], 0.0)

    def test_confidently_wrong_policy_yields_no_training_states(self) -> None:
        self.assertEqual(collect(self.config, StuckSampler())["selected_states"], 0)
        with self.assertRaisesRegex(RuntimeError, "nothing for GRPO"):
            load_training_states(Path(self.config["states_path"]), self.config)

    def test_loading_rejects_edits_and_other_policies(self) -> None:
        collect(self.config, self.uncertain)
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


class GroupRecorderTests(unittest.TestCase):
    columns = {
        "task_id": ["easy"] * 4, "seed": [0] * 4, "state_step": [0] * 4,
        "prefix_actions": ["[]"] * 4,
    }

    @staticmethod
    def reward(completions, **kwargs):
        del kwargs
        return [float(len(text)) for text in completions]

    def test_counts_logs_and_stops_without_variation(self) -> None:
        with tempfile.TemporaryDirectory() as folder:
            log = Path(folder) / "groups.jsonl"
            recorder = GroupRecorder(self.reward, 2, log, patience=2)
            recorder(["a", "bb", "a", "a"], **self.columns)
            self.assertEqual((recorder.groups, recorder.varied_groups), (2, 1))
            self.assertIsNone(recorder.stop_reason)
            recorder(["a", "a", "a", "a"], **self.columns)
            self.assertIn("without variation", recorder.stop_reason)
            self.assertEqual(len(log.read_text(encoding="utf-8").splitlines()), 4)

    def test_stops_on_collapse_but_not_on_the_expert_action(self) -> None:
        # The expert assigns first in every easy episode.
        for name, collapsed in (("resolve_ticket", True), ("assign_ticket", False)):
            recorder = GroupRecorder(self.reward, 2, collapse_window=2)
            recorder([json.dumps(build_action_payload(name, 1))] * 4, **self.columns)
            self.assertEqual(recorder.stop_reason is not None, collapsed)


class EvaluationTests(unittest.TestCase):
    def test_validation_uses_unseen_seeds_and_needs_a_real_gain(self) -> None:
        config = {**load_config(CONFIG_PATH), "validation_journeys": 6, "validation_standard_per_task": 2}
        starts = evaluate_grpo.validation_starts(config)
        for _, seed in starts["varied"]:
            self.assertIn(seed, varied_seeds("validation"))
        self.assertTrue(all(1000 <= seed < 1200 for _, seed in starts["standard"]))
        expert = ExpertSampler()
        for task_id, seed in starts["varied"] + starts["standard"]:
            env = journey_environment(seed)
            text = env.reset(task_id=task_id, seed=seed, observation_mode="neutral").text
            while not env.state.done:
                action = expert_action_for_environment(env)
                expert.answers[text] = json.dumps(action)
                text = env.step(type("A", (), {"assignee": None, "priority": None, "comment": None,
                                               "reason": None, **action})()).text
        good, bad = (
            {name: evaluate_grpo.run_episodes(rows, sampler) for name, rows in starts.items()}
            for sampler in (expert, StuckSampler())
        )
        self.assertTrue(all(row["completed"] and not row["stuck"] for row in good["varied"]))
        self.assertTrue(all(row["stuck"] for row in bad["varied"]))

        def verdict(before, after):
            return evaluate_grpo.decide(
                {name: evaluate_grpo.compare_episodes(before[name], after[name]) for name in starts}
            )["passed"]

        self.assertTrue(verdict(bad, good))
        self.assertFalse(verdict(good, good))
        self.assertFalse(verdict(good, bad))

    def test_returns_match_the_shared_rollout_code(self) -> None:
        """Invalid and rejected actions must cost the same as in other evaluations."""

        env = JiraTaskEnvironment()
        env.reset(task_id="medium", seed=1000, observation_mode="neutral")
        texts = [StuckSampler.text, "not json", json.dumps(expert_action_for_environment(env))]

        class Scripted:
            name = "scripted"

            def __init__(self) -> None:
                self.calls = 0

            def next(self) -> str:
                self.calls += 1
                return texts[self.calls % 3]

            def greedy(self, prompts):
                return [self.next() for _ in prompts]

            def decide(self, observation, history):
                del observation, history
                text = self.next()
                action = json.loads(text) if text != "not json" else None
                return PolicyDecision(action, raw_response=text)

        ours = evaluate_grpo.run_episodes([("medium", 1000)], Scripted())[0]
        shared = collect_episode(Scripted(), "medium", 1000, observation_mode="neutral")
        self.assertEqual(len(ours["actions"]), len(shared.steps))
        self.assertAlmostEqual(ours["return"], shared.total_reward, places=5)


class JourneyEnvironmentTests(unittest.TestCase):
    def test_seed_decides_the_environment(self) -> None:
        self.assertIs(type(journey_environment(5)), JiraTaskEnvironment)
        env = journey_environment(FIRST_TRAIN_SEED)
        self.assertIsInstance(env, VariedJiraEnvironment)
        again = journey_environment(FIRST_TRAIN_SEED)
        task = build_varied_scenario(FIRST_TRAIN_SEED)["task_id"]
        texts = [
            e.reset(task_id=task, seed=FIRST_TRAIN_SEED, observation_mode="neutral").text
            for e in (env, again)
        ]
        self.assertEqual(texts[0], texts[1])


if __name__ == "__main__":
    unittest.main()
