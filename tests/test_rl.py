"""Tests for the RL loop's journeys, weights, checkpoint choice, and final test."""

import json
import tempfile
import unittest
from importlib.util import find_spec
from itertools import islice
from pathlib import Path
from unittest import mock

from experiment_splits import SPLIT_RANGES
from policies import build_action_payload
from tasks.varied_scenarios import varied_seeds
from training import evaluate_final, rl
from training.evaluate_grpo import validation_starts
from training.failure_states import FIRST_TRAIN_SEED
from training.grpo import expert_action_for_environment
from training.ood_overlap import state_signature


CONFIG_PATH = Path(__file__).resolve().parents[1] / "training" / "rl_config.json"
WRONG = '{"action":"start_work","ticket_id":1}'


def expert(journey: rl.LiveJourney) -> str:
    return json.dumps(expert_action_for_environment(journey.env))


class JourneyTests(unittest.TestCase):
    def test_training_uses_training_seeds_and_some_standard_episodes(self) -> None:
        episodes = list(islice(rl.training_episodes(0.15, 1), 400))
        standard = [seed for _, seed in episodes if seed in SPLIT_RANGES["train"]]
        varied = [seed for _, seed in episodes if seed not in SPLIT_RANGES["train"]]
        self.assertTrue(30 < len(standard) < 90)
        self.assertTrue(all(s in varied_seeds("train") and s >= FIRST_TRAIN_SEED for s in varied))

    def test_scoring_does_not_move_the_journey(self) -> None:
        journey = rl.LiveJourney("medium", 0, 3)
        before = journey.text
        self.assertEqual(journey.score(expert(journey)), 1.0)
        self.assertEqual(journey.score(WRONG), 0.0)
        self.assertEqual(journey.score("not json"), 0.0)
        self.assertEqual(journey.text, before)
        journey.advance(expert(journey), 1.0)
        self.assertEqual(journey.score(expert(journey)), 1.0)

    def test_expert_moves_after_a_long_run_of_mistakes(self) -> None:
        journey = rl.LiveJourney("hard", 0, 3)
        for _ in range(3):
            journey.advance(WRONG, 0.0)
        self.assertFalse(any(ticket.status == "in_progress" and ticket.priority == "high"
                             or ticket.priority == "high" and ticket.assigned_to
                             for ticket in journey.env._tickets))
        journey.advance(WRONG, 0.0)
        self.assertTrue(any(ticket.priority == "high" and ticket.assigned_to
                            for ticket in journey.env._tickets))

    def test_pool_replaces_finished_journeys_and_skips_suite_states(self) -> None:
        config = {**rl.load_config(CONFIG_PATH), "live_journeys": 6}
        probe = rl.JourneyPool(config, 1, set())
        index = next(i for i in range(6) if probe[i].seed >= FIRST_TRAIN_SEED)
        reserved = {state_signature(probe[index].env)}
        pool = rl.JourneyPool(config, 1, reserved)
        for _ in range(60):
            for i in range(6):
                self.assertFalse(pool[i].done)
                if pool[i].seed >= FIRST_TRAIN_SEED:
                    self.assertNotIn(state_signature(pool[i].env), reserved)
                pool.advance(i, expert(pool[i]), 1.0)


class UpdateTests(unittest.TestCase):
    def test_weights_sum_to_zero_and_merge_repeats(self) -> None:
        weights = rl.answer_weights([[1, 2], [3], [1, 2], [3, 4]], [1.0, 0.0, 1.0, 0.0])
        self.assertEqual(set(weights), {(1, 2), (3,), (3, 4)})
        self.assertAlmostEqual(weights[(1, 2)], 0.25)
        self.assertAlmostEqual(weights[(3,)], -0.125)
        self.assertAlmostEqual(sum(weights.values()), 0.0)

    def test_checkpoint_choice_protects_the_standard_episodes(self) -> None:
        def scores(varied, standard, value=3.77):
            return {
                "varied": {"completed": varied, "return": varied},
                "standard": {"completed": standard, "return": value},
            }

        start = scores(0.70, 1.0)
        self.assertTrue(rl.is_better(scores(0.75, 1.0), start, start))
        self.assertFalse(rl.is_better(scores(0.70, 1.0), start, start))
        self.assertFalse(rl.is_better(scores(0.75, 0.98), start, start))
        self.assertFalse(rl.is_better(scores(0.75, 1.0, 3.729), start, start))
        self.assertFalse(rl.is_better(scores(0.72, 1.0), scores(0.75, 1.0), start))


@unittest.skipUnless(find_spec("torch") and find_spec("transformers"), "needs the training packages")
class SharedPromptTests(unittest.TestCase):
    def test_sharing_the_prompt_gives_the_same_probabilities(self) -> None:
        import torch
        from transformers import Qwen3Config, Qwen3ForCausalLM

        torch.manual_seed(0)
        model = Qwen3ForCausalLM(Qwen3Config(
            vocab_size=50, hidden_size=16, intermediate_size=32, num_hidden_layers=2,
            num_attention_heads=2, num_key_value_heads=1, head_dim=8,
        )).eval()
        prompt, answers = [4, 5, 6, 7], [[8, 9, 10], [11], [12, 13]]
        shared = rl.answer_log_probabilities(model, prompt, answers, 1.5)
        for answer, value in zip(answers, shared, strict=True):
            logits = model(torch.tensor([prompt + answer])).logits[0, len(prompt) - 1 : -1]
            logs = (logits / 1.5).log_softmax(-1)
            alone = sum(logs[i, token] for i, token in enumerate(answer))
            self.assertAlmostEqual(float(value), float(alone), places=4)


class FinalTestTests(unittest.TestCase):
    def test_final_journeys_are_unused_and_the_original_60_are_kept(self) -> None:
        parts = list(evaluate_final.final_parts())
        sizes: dict[str, int] = {}
        for group, _, starts, _ in parts:
            sizes[group] = sizes.get(group, 0) + len(starts)
        self.assertEqual(sizes, {"new_varied": 1000, "new_harder": 280, "original": 60})
        final = {seed for group, _, starts, _ in parts if group == "new_varied" for _, seed in starts}
        chosen_on = {seed for _, seed in validation_starts(rl.load_config(CONFIG_PATH))["varied"]}
        self.assertTrue(final <= set(varied_seeds("validation")))
        self.assertFalse(final & (chosen_on | set(range(30_000, 30_120))))

    def test_models_are_compared_once_and_resumed(self) -> None:
        full = list(evaluate_final.final_parts())
        first = {}
        for group, part, starts, make_env in full:
            first.setdefault(group, (group, part, starts[:4], make_env))

        class Stuck:
            loads = 0

            def greedy(self, prompts):
                return [WRONG] * len(prompts)

        def load():
            Stuck.loads += 1
            return Stuck()

        with tempfile.TemporaryDirectory() as folder, mock.patch.object(
            evaluate_final, "final_parts", lambda: iter(first.values())
        ):
            rows = evaluate_final.play("sft", "a", Path(folder), load)
            self.assertEqual(rows, evaluate_final.play("sft", "a", Path(folder), load))
            self.assertEqual(Stuck.loads, 1)
            with self.assertRaises(SystemExit):
                evaluate_final.play("sft", "b", Path(folder), load)
        better = {
            group: [{**row, "completed": True} for row in episodes]
            for group, episodes in rows.items()
        }
        self.assertTrue(evaluate_final.judge(rows, better)["rl_improved"])
        self.assertFalse(evaluate_final.judge(rows, rows)["rl_improved"])
        self.assertFalse(evaluate_final.judge(better, rows)["rl_improved"])


class ActionPayloadTests(unittest.TestCase):
    def test_longest_expert_answer_fits_the_token_limit(self) -> None:
        # Each token covers at least one character; IDs have at most five digits.
        answer = json.dumps(build_action_payload("assign_ticket", 99_999), separators=(",", ":"))
        self.assertLess(len(answer) / 2, rl.load_config(CONFIG_PATH)["max_completion_length"])


if __name__ == "__main__":
    unittest.main()
