"""Tests for varied training journeys and their separation from the test suite."""

import json
import random
import tempfile
import unittest
from collections import Counter
from pathlib import Path

from experiment_splits import SPLIT_RANGES
from models import JiraTaskAction
from policies import RuleBasedPolicy
from server.jira_environment import JiraTaskEnvironment
from tasks.ood_scenarios import OOD_FAMILIES, OOD_QUEUE_SIZES, OOD_SEED_RANGES, build_ood_scenario
from tasks.varied_scenarios import (
    HELD_OUT_DEPENDENCIES,
    HELD_OUT_STYLE,
    QUEUE_SIZES,
    RESERVED_SHAPES,
    STYLES,
    VARIED_SEED_RANGES,
    build_varied_scenario,
    graph_shape,
    render_varied,
    varied_seeds,
)
from training import varied_journeys as journeys
from training.evaluate_varied_decisions import is_right
from training.journey_diversity import describe, overlap_with_suite
from training.sft import dataset_files, load_config


ROOT = Path(__file__).resolve().parents[1]
TRAIN = varied_seeds("train")[:150]
VALIDATION = varied_seeds("validation")[:150]


class VariedScenarioTests(unittest.TestCase):
    def test_seed_ranges_never_touch_another_split(self) -> None:
        ranges = [*SPLIT_RANGES.values(), *OOD_SEED_RANGES.values(), *VARIED_SEED_RANGES.values()]
        self.assertEqual(len(set().union(*ranges)), sum(map(len, ranges)))

    def test_generation_is_reproducible(self) -> None:
        self.assertEqual(build_varied_scenario(TRAIN[3]), build_varied_scenario(TRAIN[3]))
        self.assertEqual(journeys.varied_journey(TRAIN[3]), journeys.varied_journey(TRAIN[3]))

    def test_every_suite_graph_is_a_reserved_shape(self) -> None:
        for family in OOD_FAMILIES:
            for seed in list(OOD_SEED_RANGES["ood_test"])[:100]:
                scenario = build_ood_scenario(family, seed)
                if scenario["dependency_shape"] not in {"none", "training"}:
                    self.assertIn(graph_shape(scenario["dependencies"]), RESERVED_SHAPES)

    def test_suite_sizes_shapes_and_validation_only_parts_stay_out_of_training(self) -> None:
        self.assertFalse(set(QUEUE_SIZES) & set(OOD_QUEUE_SIZES))
        scenarios = [build_varied_scenario(seed) for seed in TRAIN]
        self.assertFalse({item["dependency_shape"] for item in scenarios} & RESERVED_SHAPES)
        self.assertNotIn(HELD_OUT_STYLE, {item["style"] for item in scenarios})
        self.assertNotIn(HELD_OUT_DEPENDENCIES, {item["dependency_family"] for item in scenarios})
        validation = [build_varied_scenario(seed) for seed in VALIDATION]
        self.assertIn(HELD_OUT_STYLE, {item["style"] for item in validation})
        self.assertIn(HELD_OUT_DEPENDENCIES, {item["dependency_family"] for item in validation})

    def test_no_closed_ticket_depends_on_an_open_one(self) -> None:
        for seed in (*TRAIN, *VALIDATION):
            scenario = build_varied_scenario(seed)
            status = {ticket["id"]: ticket["status"] for ticket in scenario["initial_tickets"]}
            for ticket_id, blockers in scenario["dependencies"].items():
                if status[ticket_id] == "resolved":
                    self.assertEqual({status[blocker] for blocker in blockers}, {"resolved"})

    def test_every_fact_changes_every_wording(self) -> None:
        first = {"id": 4001, "title": "One", "priority": "low", "status": "open",
                 "assigned_to": None, "blockers": [4002], "detail": ""}
        second = {"id": 4002, "title": "Two", "priority": "high", "status": "in_progress",
                  "assigned_to": "farah", "blockers": [], "detail": ""}
        changes = {"id": 4003, "title": "Three", "priority": "medium", "status": "resolved",
                   "assigned_to": "yusuf", "blockers": []}
        for style in STYLES:
            for words in range(3):
                # Only the freeform style uses the layout number.
                for layout in range(20 if style == "freeform" else 1):
                    base = render_varied(style, words, [first, second], 1, 9, "Goal.", layout)
                    for name, value in changes.items():
                        tickets = [{**first, name: value}, second]
                        changed = render_varied(style, words, tickets, 1, 9, "Goal.", layout)
                        self.assertNotEqual(base, changed, (style, words, layout, name))


class VariedJourneyTests(unittest.TestCase):
    def test_all_journeys_finish_and_expert_moves_always_work(self) -> None:
        productive = {"ticket_assigned", "work_started", "ticket_resolved"}
        for seed in (*TRAIN, *VALIDATION):
            journey = journeys.varied_journey(seed)
            self.assertTrue(journey.completed, seed)
            for decision in journey.decisions[:2]:
                env = journeys.environment_before(seed, decision.step)
                self.assertEqual(env._build_observation(), decision.observation)
                self.assertTrue(is_right(env, decision.action))
                result = env.step(JiraTaskAction(**decision.action))
                self.assertIn(result.metadata["action_effect"], productive)

    def test_state_expert_matches_the_original_expert(self) -> None:
        text_expert = RuleBasedPolicy()
        for seed in TRAIN[:60]:
            for decision in journeys.varied_journey(seed).decisions[:4]:
                env = journeys.environment_before(seed, decision.step)
                text = JiraTaskEnvironment._build_neutral_observation(env)
                self.assertEqual(text_expert.decide(text, []).action, decision.action)

    def test_each_kind_of_mistake_does_what_it_says(self) -> None:
        seen: Counter = Counter()
        for seed in TRAIN:
            env = journeys.VariedJiraEnvironment(6)
            env.reset(task_id=build_varied_scenario(seed)["task_id"], seed=seed, observation_mode="neutral")
            rng = random.Random(seed)
            kind, action = journeys.propose_mistake(env, rng)
            self.assertFalse(is_right(env, action), (seed, kind))
            effect = env.step(JiraTaskAction(**action)).metadata["action_effect"]
            refused = journeys._RESULTS[effect].startswith("refused")
            self.assertEqual(refused, kind in journeys.REJECTED, (kind, effect))
            seen[kind] += 1
        self.assertEqual(set(seen), {*journeys.REJECTED, *journeys.ACCEPTED})

    def test_scarce_situations_are_well_represented(self) -> None:
        kept = [
            decision
            for seed in TRAIN
            for decision in journeys.select_decisions(journeys.varied_journey(seed), set(), 6)[0]
        ]
        for name in journeys.SCARCE_SITUATIONS:
            share = sum(name in decision.situations for decision in kept) / len(kept)
            self.assertGreater(share, 0.1, name)

    def test_result_line_also_follows_ordinary_moves(self) -> None:
        after = Counter(
            bool(decision.after_mistake)
            for seed in TRAIN
            for decision in journeys.varied_journey(seed).decisions
            if "Last command:" in decision.observation
        )
        self.assertGreater(after[False], after[True])
        self.assertGreater(after[True], 0)

    def test_varied_journeys_are_measurably_less_alike(self) -> None:
        old = describe(journeys.original_journeys("train", 50))
        new = describe([journeys.varied_journey(seed) for seed in TRAIN])
        self.assertGreater(new["distinct_action_sequences"], 5 * old["distinct_action_sequences"])
        self.assertGreater(new["distinct_starting_states"], 10 * old["distinct_starting_states"])


class VariedDatasetTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls._folder = tempfile.TemporaryDirectory()
        cls.addClassCleanup(cls._folder.cleanup)
        cls.data = Path(cls._folder.name)
        journeys.generate(cls.data, train_journeys=60, validation_journeys=60, decisions_per_journey=4)
        cls.rows = {
            split: [json.loads(line) for line in (cls.data / f"{split}.jsonl").read_text().splitlines()]
            for split in ("train", "validation", "test")
        }

    def test_original_examples_are_kept_and_test_split_has_nothing_new(self) -> None:
        counts = {split: Counter(row["source"] for row in rows) for split, rows in self.rows.items()}
        self.assertEqual(counts["train"]["neutral"], 2500)
        self.assertEqual(counts["validation"]["neutral"], 500)
        self.assertEqual(dict(counts["test"]), {"neutral": 500})
        self.assertGreater(counts["train"]["varied"], 150)

    def test_written_files_share_nothing_with_the_suite(self) -> None:
        report = overlap_with_suite(self.data)  # raises on any overlap
        self.assertGreater(report["train"]["varied_rows"], 0)

    def test_validator_rejects_a_mistake_used_as_a_target(self) -> None:
        row = next(row for row in self.rows["train"] if row["source"] == "varied")
        broken = json.loads(json.dumps(row))
        ticket_id = json.loads(row["messages"][2]["content"])["ticket_id"]
        broken["messages"][2]["content"] = json.dumps(
            {"action": "add_comment", "ticket_id": ticket_id, "comment": "x"}
        )
        with self.assertRaisesRegex(ValueError, "not an expert workflow action"):
            journeys.validate_rows([broken], "train")


class SFTV3SetupTests(unittest.TestCase):
    def test_config_can_resume_after_a_lost_session(self) -> None:
        config = load_config(ROOT / "training" / "sft_v3_config.json")
        neutral = load_config(ROOT / "training" / "sft_neutral_config.json")
        self.assertNotEqual(config["output_repo"], neutral["output_repo"])
        self.assertTrue(config["require_neutral_observations"])
        self.assertEqual(config["hub_strategy"], "checkpoint")
        # Loading the best model at the end needs saves aligned with evaluations.
        self.assertEqual(config["save_steps"] % config["eval_steps"], 0)

    def test_local_dataset_must_exist_before_training(self) -> None:
        self.assertIsNone(dataset_files({"dataset_repo": "x/y"}))
        with tempfile.TemporaryDirectory() as folder:
            with self.assertRaisesRegex(FileNotFoundError, "Generate the dataset first"):
                dataset_files({"dataset_dir": folder})
            for split in ("train", "validation", "test"):
                (Path(folder) / f"{split}.jsonl").write_text("{}\n", encoding="utf-8")
            self.assertEqual(set(dataset_files({"dataset_dir": folder})), {"train", "validation", "test"})


if __name__ == "__main__":
    unittest.main()
