"""Tests for the frozen out-of-distribution suite and its evaluator."""

import copy
import json
import tempfile
import unittest
from pathlib import Path

from experiment_splits import SPLIT_RANGES
from models import JiraTaskAction
from policies import PolicyDecision
from server.jira_environment import JiraTaskEnvironment
from tasks.ood_scenarios import (
    OOD_FAMILIES,
    OOD_RENDERERS,
    OOD_SEED_RANGES,
    TEMPLATE_BASED_FAMILIES,
    TRAINING_QUEUE_SIZES,
    build_ood_scenario,
    ood_seeds,
    render_observation,
    suite_fingerprint,
)
from training import evaluate_ood_rollouts as evaluator
from training.ood_environment import OODJiraEnvironment
from training.ood_overlap import expert_states, ood_expert_states, state_signature


ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / "training" / "ood_eval_config.json"
# Changing the frozen test split invalidates every published OOD score. If that
# is intended, rerun all policies and replace the reports with the new hash.
FROZEN_FINGERPRINT = "06a3ae3e872137b9c9feca92823e8927073c396f4b0665045e16c671ac355b4c"


class OODScenarioTests(unittest.TestCase):
    def test_test_split_is_frozen(self) -> None:
        self.assertEqual(suite_fingerprint("ood_test"), FROZEN_FINGERPRINT)

    def test_reserved_seeds_do_not_touch_any_other_split(self) -> None:
        ranges = [*SPLIT_RANGES.values(), *OOD_SEED_RANGES.values()]
        self.assertEqual(len(set().union(*ranges)), sum(map(len, ranges)))

    def test_dependencies_are_valid_and_acyclic(self) -> None:
        for family in OOD_FAMILIES:
            for seed in ood_seeds():
                scenario = build_ood_scenario(family, seed)
                remaining = {ticket["id"]: set(scenario["dependencies"].get(ticket["id"], []))
                             for ticket in scenario["initial_tickets"]}
                while remaining:
                    ready = {key for key, blockers in remaining.items() if not blockers & set(remaining)}
                    self.assertTrue(ready, f"cycle in {family} {seed}")
                    remaining = {key: value for key, value in remaining.items() if key not in ready}

    def test_families_vary_what_they_claim(self) -> None:
        def scenarios(family: str) -> list[dict]:
            return [build_ood_scenario(family, seed) for seed in ood_seeds()]

        self.assertTrue(all(item["queue_size"] not in TRAINING_QUEUE_SIZES
                            for item in scenarios("queue_size")))
        self.assertEqual({item["renderer"] for item in scenarios("wording")}, set(OOD_RENDERERS))
        for item in scenarios("priority_conflict"):
            urgent = [ticket for ticket in item["initial_tickets"] if ticket["priority"] == "high"]
            self.assertGreaterEqual(len(urgent), 2)
        for item in scenarios("partial_state"):
            self.assertTrue(any(ticket["status"] == "in_progress" and not ticket["assigned_to"]
                                for ticket in item["initial_tickets"]))
        for item in scenarios("dependency_shape"):
            if item["dependency_shape"] == "inverted":
                priority = {ticket["id"]: ticket["priority"] for ticket in item["initial_tickets"]}
                (blocked, (blocker,)), = item["dependencies"].items()
                self.assertEqual((priority[blocked], priority[blocker]), ("high", "low"))

    def test_recovery_starts_with_a_genuine_rejected_action(self) -> None:
        for seed in ood_seeds():
            env = OODJiraEnvironment("recovery")
            text = env.reset(task_id=build_ood_scenario("recovery", seed)["task_id"], seed=seed).text
            self.assertEqual(env.state.step, 1)
            self.assertRegex(text, r"Result of the previous action: .*(failed|no_effect|blocked)")


class OODObservationTests(unittest.TestCase):
    TICKETS = [
        {"id": 4001, "title": "One", "priority": "low", "status": "open", "assigned_to": None,
         "blockers": [4002], "detail": "Note."},
        {"id": 4002, "title": "Two", "priority": "high", "status": "in_progress",
         "assigned_to": "Lin Wei", "blockers": [], "detail": "Note."},
    ]

    def test_every_fact_changes_every_rendering(self) -> None:
        changes = {"id": [4003], "priority": ["medium", "high"], "status": ["in_progress", "resolved"],
                   "assigned_to": ["tomasz"], "blockers": [[]]}
        for renderer in OOD_RENDERERS:
            seen = {render_observation(renderer, self.TICKETS, 0, 9)}
            count = 1
            for field, values in changes.items():
                for value in values:
                    tickets = copy.deepcopy(self.TICKETS)
                    tickets[0][field] = value
                    seen.add(render_observation(renderer, tickets, 0, 9))
                    count += 1
            self.assertEqual(len(seen), count, renderer)

    def test_new_wording_neither_reuses_the_old_format_nor_hints(self) -> None:
        for renderer in OOD_RENDERERS:
            text = render_observation(renderer, self.TICKETS, 0, 9).lower()
            for phrase in ("ticket #", "recommended", "focus", "best next", "ready to"):
                self.assertNotIn(phrase, text)
            self.assertTrue(all(name in text for name in ("assign_ticket", "start_work", "resolve_ticket")))


class OODOverlapTests(unittest.TestCase):
    def test_signature_ignores_names_but_not_structure(self) -> None:
        first, second = JiraTaskEnvironment(), JiraTaskEnvironment()
        first.reset(task_id="hard", seed=1)
        second.reset(task_id="hard", seed=1)
        mapping = {ticket.id: index for index, ticket in enumerate(reversed(second._tickets), 1)}
        for ticket in second._tickets:
            ticket.id, ticket.title = mapping[ticket.id], "renamed"
            ticket.assigned_to = ticket.assigned_to and "someone"
        second._dependencies = {mapping[key]: [mapping[item] for item in value]
                                for key, value in second._dependencies.items()}
        second._tickets.reverse()
        self.assertEqual(state_signature(first), state_signature(second))
        second._dependencies = {}
        self.assertNotEqual(state_signature(first), state_signature(second))

    def test_structural_families_start_from_states_never_seen_in_training(self) -> None:
        # All starting structures appear early; the full 1,000-seed check is in
        # ``python -m training.ood_overlap``.
        seen = set(expert_states("train", 200))
        for family in set(OOD_FAMILIES) - set(TEMPLATE_BASED_FAMILIES):
            starts = {episode[0] for episode in ood_expert_states(family, "ood_test", 40)}
            self.assertFalse(starts & seen, family)


class OODEvaluatorTests(unittest.TestCase):
    def test_rules_solve_every_scenario_in_the_minimum_steps(self) -> None:
        for family in OOD_FAMILIES:
            for seed in ood_seeds():
                scenario = build_ood_scenario(family, seed)
                episode = evaluator.run_episode(
                    family, scenario["task_id"], seed,
                    lambda env: evaluator.scripted_policy("rule_state", env, 0),
                )
                self.assertTrue(episode["completed"], f"{family} {seed}")
                self.assertEqual(len(episode["steps"]), scenario["minimum_steps"])
                self.assertEqual(episode["resolved_fraction"], 1.0)

    def test_policy_sees_new_wording_and_bad_output_is_not_repaired(self) -> None:
        prompts = []

        class Broken:
            name = "broken"

            def decide(self, observation, history):
                prompts.append(observation)
                return PolicyDecision(None, raw_response="?", error="invalid_action_schema")

        seed = ood_seeds()[0]
        task_id = build_ood_scenario("wording", seed)["task_id"]
        episode = evaluator.run_episode("wording", task_id, seed, lambda env: Broken())
        self.assertNotIn("Jira Simulation State", prompts[0])
        self.assertFalse(episode["completed"])
        self.assertEqual(episode["invalid_actions"], len(episode["steps"]))

    def test_config_covers_base_and_sft_on_the_reserved_split(self) -> None:
        config = evaluator.load_config(CONFIG)
        self.assertEqual(config["split"], "ood_test")
        self.assertEqual([model["adapter_repo"] for model in config["models"]],
                         [None, "chirag070901/jirarl-qwen3-0.6b-sft-neutral-v2"])

    def test_wilson_interval_matches_known_values(self) -> None:
        self.assertEqual(evaluator.wilson_interval(10, 10), [0.7225, 1.0])
        self.assertEqual(evaluator.wilson_interval(5, 10), [0.2366, 0.7634])

    def test_interrupted_run_resumes_and_rejects_other_settings(self) -> None:
        specs = evaluator.episode_specs("ood_dev", 3)[:4]
        calls = []

        def policy_for(env):
            calls.append(env)
            return evaluator.scripted_policy("rule_state", env, 0)

        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "rollouts.jsonl"
            full = evaluator.evaluate_policy("rule", specs, policy_for, path, "key")
            text = path.read_text(encoding="utf-8")
            path.write_text(text[:-20], encoding="utf-8")  # cut the last episode short
            calls.clear()
            resumed = evaluator.evaluate_policy("rule", specs, policy_for, path, "key")
            self.assertEqual(len(calls), 1)
            self.assertEqual(json.dumps(resumed), json.dumps(full))
            self.assertEqual(path.read_text(encoding="utf-8"), text)
            with self.assertRaises(SystemExit):
                evaluator.evaluate_policy("rule", specs, policy_for, path, "other")

    def test_paired_comparison_counts_each_direction(self) -> None:
        def episodes(outcomes):
            return [{"group": "wording", "task_id": "easy", "seed": seed, "completed": outcome}
                    for seed, outcome in enumerate(outcomes)]

        result = evaluator.compare(episodes([True, True, False, True]), episodes([False, True, True, False]))
        self.assertEqual(result["completion_difference"], 0.25)
        self.assertEqual((result["candidate_only_completed"], result["baseline_only_completed"]), (2, 1))


if __name__ == "__main__":
    unittest.main()
