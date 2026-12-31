"""Collect training states where the SFT policy makes mistakes.

GRPO only learns from a prompt when its sampled candidates earn different
rewards, so this module looks for such states:

1. Let the policy play varied training journeys greedily. After a few wrong
   actions in a row, which is how it usually gets stuck, the expert makes one
   move so the rest of the journey is visited too.
2. Sample several actions at its mistakes and at some states it got right.
3. Keep states where the rewards differ, preferring those it gets wrong.

States are stored as the actions that reach them, so rewards still come from
replaying the real environment. Which states vary is estimated again with fresh
samples before training, because the probe that selected them is biased upward.
Seeds come from the varied training range, after the ones SFT-v3 trained on, and
states on the harder test suite's expert paths are skipped.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import random
import sys
from collections import Counter
from pathlib import Path
from typing import Any, Protocol, Sequence


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from models import JiraTaskAction
from policies import SYSTEM_PROMPT, normalize_action
from tasks.varied_scenarios import build_varied_scenario, varied_seeds
from training.grpo import (
    expert_action_for_environment,
    journey_environment,
    load_config,
    reconstruct_environment,
    score_priority_progress,
)
from training.ood_overlap import state_signature
from training.varied_journeys import reserved_suite_states


# SFT-v3 trained on the first 1,200 varied training seeds and used the first 120
# validation seeds to choose a checkpoint.
FIRST_TRAIN_SEED = 12_000
FIRST_VALIDATION_SEED = 31_000


class Sampler(Protocol):
    """Anything that can answer prompts; tests use a scripted stand-in."""

    def greedy(self, prompts: Sequence[list[dict[str, str]]]) -> list[str]: ...

    def sample(
        self, prompts: Sequence[list[dict[str, str]]], count: int, seed: int
    ) -> list[list[str]]: ...


class TextSampler:
    """Generate actions with the same decoding settings GRPO trains with."""

    def __init__(self, model, tokenizer, config: dict[str, Any]) -> None:
        self._model = model
        self._tokenizer = tokenizer
        self._config = config
        self._batch_size = int(config.get("probe_batch_size", 8))

    @property
    def model(self):
        return self._model

    def decode(self, ids: Sequence[int]) -> str:
        return self._tokenizer.decode(ids, skip_special_tokens=True).strip()

    def encode_prompt(self, prompt: list[dict[str, str]]) -> list[int]:
        text = self._tokenizer.apply_chat_template(
            prompt, tokenize=False, add_generation_prompt=True, enable_thinking=False
        )
        return self._tokenizer(text, add_special_tokens=False)["input_ids"]

    def encode_answer(self, text: str) -> list[int]:
        return [
            *self._tokenizer(text, add_special_tokens=False)["input_ids"],
            self._tokenizer.eos_token_id,
        ]

    def _generate(self, prompts, count: int, **options: Any) -> list[list[str]]:
        return [
            [self.decode(ids) for ids in group]
            for _, group in self.generate_ids(prompts, count, **options)
        ]

    def generate_ids(
        self, prompts, count: int, **options: Any
    ) -> list[tuple[list[int], list[list[int]]]]:
        """Return each prompt's tokens and its answers' tokens, end token included."""

        import torch
        from transformers import DynamicCache

        was_training = self._model.training
        self._model.eval()
        texts = [
            self._tokenizer.apply_chat_template(
                prompt, tokenize=False, add_generation_prompt=True, enable_thinking=False
            )
            for prompt in prompts
        ]
        # Similar lengths together, so little of a batch is padding.
        order = sorted(range(len(texts)), key=lambda index: len(texts[index]))
        end = self._tokenizer.eos_token_id
        answers: list[Any] = [None for _ in texts]
        # Sampling holds ``count`` sequences per prompt, and 16 prompts of 8 ran out
        # of memory on a T4.
        size = max(1, self._batch_size // 4) if count > 1 else self._batch_size
        for start in range(0, len(order), size):
            batch = order[start : start + size]
            encoded = self._tokenizer(
                [texts[index] for index in batch],
                return_tensors="pt",
                padding=True,
                padding_side="left",
                add_special_tokens=False,
            ).to(self._model.device)
            ids, mask = encoded["input_ids"], encoded["attention_mask"]
            with torch.inference_mode():
                # Read each prompt once and share it between its samples.
                cache = DynamicCache()
                self._model(
                    input_ids=ids[:, :-1],
                    attention_mask=mask[:, :-1],
                    position_ids=(mask.cumsum(-1) - 1).clamp(min=0)[:, :-1],
                    past_key_values=cache,
                    use_cache=True,
                    logits_to_keep=1,
                )
                cache.batch_repeat_interleave(count)
                output = self._model.generate(
                    input_ids=ids.repeat_interleave(count, dim=0),
                    attention_mask=mask.repeat_interleave(count, dim=0),
                    past_key_values=cache,
                    max_new_tokens=int(self._config["max_completion_length"]),
                    pad_token_id=self._tokenizer.pad_token_id,
                    use_cache=True,
                    **options,
                )
            generated = output[:, ids.shape[1] :].tolist()
            for position, index in enumerate(batch):
                group = [
                    tokens[: tokens.index(end) + 1] if end in tokens else tokens
                    for tokens in generated[position * count : (position + 1) * count]
                ]
                answers[index] = (ids[position][mask[position].bool()].tolist(), group)
            # The Colab runner saves results only when a line is printed.
            if count > 1:
                print(f"Sampled {start + len(batch)}/{len(order)} states", flush=True)
        self._model.train(was_training)
        return answers

    def greedy(self, prompts):
        return [
            group[0]
            for group in self._generate(
                prompts, 1, do_sample=False, temperature=None, top_p=None, top_k=None
            )
        ]

    def sample(self, prompts, count, seed):
        import torch

        torch.manual_seed(seed)
        return self._generate(prompts, count, **self.sampling_options())

    def sampling_options(self) -> dict[str, Any]:
        return dict(
            do_sample=True,
            temperature=float(self._config["temperature"]),
            top_p=float(self._config["top_p"]),
            top_k=0,
            repetition_penalty=float(self._config["repetition_penalty"]),
        )


def load_base_model(config: dict[str, Any], *, expand: bool = False):
    """Load the base model with the 4-bit weights the SFT adapter was trained on.

    Without CUDA the weights are rounded to 4-bit and expanded again. Loading
    them unrounded changes the policy: it then disagrees with the published GPU
    decisions on states it handled correctly. ``expand`` does the same on CUDA,
    where ordinary layers run faster and this small model still fits.
    """

    import torch
    from transformers import AutoModelForCausalLM, BitsAndBytesConfig

    token = os.getenv("HF_TOKEN") or None
    use_cuda = torch.cuda.is_available()
    dtype = torch.float16 if use_cuda else torch.bfloat16
    quantized = AutoModelForCausalLM.from_pretrained(
        config["base_model"],
        token=token,
        quantization_config=BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=dtype,
        ),
        device_map="auto" if use_cuda else {"": "cpu"},
        dtype=dtype,
    )
    return quantized if use_cuda and not expand else quantized.dequantize().to(dtype)


def load_policy(
    config: dict[str, Any], adapter_repo: str, *, expand: bool = False, trainable: bool = False
) -> TextSampler:
    """Load a LoRA policy for inference on CUDA, Apple silicon, or CPU."""

    import torch
    from peft import PeftModel
    from transformers import AutoTokenizer

    token = os.getenv("HF_TOKEN") or None
    tokenizer = AutoTokenizer.from_pretrained(config["base_model"], token=token)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    model = PeftModel.from_pretrained(
        load_base_model(config, expand=expand),
        adapter_repo,
        token=token,
        is_trainable=trainable,
    )
    if not torch.cuda.is_available() and torch.backends.mps.is_available():
        model.to("mps")
    model.eval()
    return TextSampler(model, tokenizer, config)


def make_prompt(observation: str) -> list[dict[str, str]]:
    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": observation},
    ]


def score_text(row: dict[str, Any], text: str) -> float:
    env = reconstruct_environment(
        row["task_id"], row["seed"], row["state_step"], prefix_actions=row["prefix_actions"]
    )
    return score_priority_progress(env, normalize_action(text))


def visit_states(
    seeds: Sequence[int], sampler: Sampler, *, max_mistakes_in_a_row: int
) -> list[dict[str, Any]]:
    """Play each journey with the policy and record every decision it made."""

    journeys = []
    for seed in seeds:
        env = journey_environment(seed)
        task_id = build_varied_scenario(seed)["task_id"]
        text = env.reset(task_id=task_id, seed=seed, observation_mode="neutral").text
        journeys.append(
            {"env": env, "seed": seed, "task_id": task_id, "text": text, "prefix": [], "wrong": 0}
        )
    rows: list[dict[str, Any]] = []
    while live := [journey for journey in journeys if not journey["env"].state.done]:
        print(f"Visited {len(rows)} states; {len(live)} journeys still running", flush=True)
        answers = sampler.greedy([make_prompt(journey["text"]) for journey in live])
        for journey, answer in zip(live, answers, strict=True):
            env = journey["env"]
            row = {
                "prompt": make_prompt(journey["text"]),
                "task_id": journey["task_id"],
                "seed": journey["seed"],
                "state_step": len(journey["prefix"]),
                "prefix_actions": json.dumps(journey["prefix"], separators=(",", ":")),
                "source": f"after_{journey['wrong']}_mistakes",
                "signature": state_signature(env),
                "greedy": answer,
            }
            row["greedy_reward"] = score_text(row, answer)
            rows.append(row)
            journey["wrong"] = journey["wrong"] + 1 if row["greedy_reward"] < 1.0 else 0
            action = normalize_action(answer)
            if action is None or journey["wrong"] > max_mistakes_in_a_row:
                action = expert_action_for_environment(env)
                journey["wrong"] = 0
            journey["text"] = env.step(JiraTaskAction(**action)).text
            journey["prefix"].append(action)
    return rows


def probe_states(
    rows: Sequence[dict[str, Any]], sampler: Sampler, *, samples: int, seed: int
) -> list[dict[str, Any]]:
    """Add sampled rewards to visited states and say whether GRPO could learn."""

    records = []
    sampled = sampler.sample([row["prompt"] for row in rows], samples, seed)
    for row, group in zip(rows, sampled, strict=True):
        rewards = [score_text(row, candidate) for candidate in group]
        correct = "wrong" if row["greedy_reward"] < 1.0 else "right"
        varied = "with" if max(rewards) != min(rewards) else "without"
        records.append(
            {**row, "sample_rewards": rewards, "outcome": f"{correct}_{varied}_variation"}
        )
    return records


def select_training_states(
    records: Sequence[dict[str, Any]],
    *,
    max_states: int,
    max_per_journey: int,
    anchor_fraction: float,
    seed: int,
) -> list[dict[str, Any]]:
    """Keep varied states, wrong ones first, plus a few solved ones as anchors.

    Anchors give no gradient while the policy still solves them. They only act
    if training starts to break behavior the SFT policy already had.
    """

    rng = random.Random(seed)
    shuffled = rng.sample(list(records), len(records))
    # Mistakes first, so the per-journey cap drops other states before them.
    shuffled.sort(key=lambda record: record["greedy_reward"] >= 1.0)
    per_journey: Counter[tuple[int, bool]] = Counter()
    by_outcome: dict[str, list[dict[str, Any]]] = {}
    for record in shuffled:
        varied = record["outcome"].endswith("_with_variation")
        per_journey[record["seed"], varied] += 1
        if per_journey[record["seed"], varied] <= max_per_journey:
            by_outcome.setdefault(record["outcome"], []).append(record)
    varied = by_outcome.get("wrong_with_variation", []) + by_outcome.get("right_with_variation", [])
    varied = varied[: max_states - int(max_states * anchor_fraction)]
    anchor_count = int(len(varied) * anchor_fraction / (1.0 - anchor_fraction))
    selected = varied + by_outcome.get("right_without_variation", [])[:anchor_count]
    rng.shuffle(selected)
    return selected


def _wilson_lower(successes: int, total: int, z: float = 1.96) -> float:
    if total == 0:
        return 0.0
    rate = successes / total
    centre = rate + z * z / (2 * total)
    margin = z * math.sqrt(rate * (1 - rate) / total + z * z / (4 * total * total))
    return (centre - margin) / (1 + z * z / total)


def check_reward_variation(
    rows: Sequence[dict[str, Any]], sampler: Sampler, config: dict[str, Any]
) -> dict[str, Any]:
    """Measure variation with fresh samples and decide whether to train.

    Groups have the size GRPO will use, and the random seed differs from the
    probe's, so states chosen by a lucky probe do not inflate the result.
    """

    rng = random.Random(int(config["seed"]) + 1)
    subset = rng.sample(list(rows), min(int(config["variation_check_groups"]), len(rows)))
    groups = sampler.sample(
        [row["prompt"] for row in subset],
        int(config["num_generations"]),
        int(config["seed"]) + 1,
    )
    varied = 0
    for row, group in zip(subset, groups, strict=True):
        rewards = [score_text(row, text) for text in group]
        varied += max(rewards) != min(rewards)
    rate = varied / len(subset) if subset else 0.0
    checks = {
        "enough_states": len(rows) >= int(config["min_training_states"]),
        "enough_variation": rate >= float(config["min_reward_variation_rate"]),
    }
    return {
        "passed": all(checks.values()),
        "checks": checks,
        "training_states": len(rows),
        "groups_checked": len(subset),
        "groups_with_variation": varied,
        "variation_rate": round(rate, 6),
        "variation_rate_95_lower": round(_wilson_lower(varied, len(subset)), 6),
        "required_variation_rate": float(config["min_reward_variation_rate"]),
    }


def _file_hash(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_training_states(path: Path, config: dict[str, Any]) -> list[dict[str, Any]]:
    """Load collected states, refusing other policies' states and held-out seeds."""

    report_path = path.with_name("report.json")
    if not path.exists() or not report_path.exists():
        raise RuntimeError(
            f"No collected states at {path}. Run python -m training.failure_states first."
        )
    report = json.loads(report_path.read_text(encoding="utf-8"))
    if report["states_sha256"] != _file_hash(path):
        raise RuntimeError("Collected states do not match their report; collect them again")
    if report["adapter_repo"] != config["sft_adapter_repo"]:
        raise RuntimeError("States were collected from a different starting policy")
    columns = ("prompt", "task_id", "seed", "state_step", "prefix_actions", "source")
    rows = [
        {key: record[key] for key in columns}
        for record in map(json.loads, path.read_text(encoding="utf-8").splitlines())
    ]
    if any(row["seed"] not in varied_seeds("train") for row in rows):
        raise RuntimeError("Training states must come from varied training seeds only")
    if not rows:
        raise RuntimeError("No state produced reward variation; there is nothing for GRPO to learn")
    return rows


def rate(part: Sequence[Any], whole: Sequence[Any]) -> float | None:
    return round(len(part) / len(whole), 6) if whole else None


def collect(config: dict[str, Any], sampler: Sampler) -> dict[str, Any]:
    """Visit, probe, and select states, then write them with a report."""

    seed = int(config["seed"])
    rng = random.Random(seed)
    train_seeds = [value for value in varied_seeds("train") if value >= FIRST_TRAIN_SEED]
    visited = visit_states(
        train_seeds[: int(config["train_journeys"])],
        sampler,
        max_mistakes_in_a_row=int(config["max_mistakes_in_a_row"]),
    )
    reserved = reserved_suite_states()
    allowed = [row for row in visited if row.pop("signature") not in reserved]
    wrong = [row for row in allowed if row["greedy_reward"] < 1.0]
    right = [row for row in allowed if row["greedy_reward"] >= 1.0]
    right_probed = rng.sample(right, min(int(config["probe_right_states"]), len(right)))
    records = probe_states(
        wrong + right_probed, sampler, samples=int(config["probe_samples"]), seed=seed
    )
    selected = select_training_states(
        records,
        max_states=int(config["max_training_states"]),
        max_per_journey=int(config["max_states_per_journey"]),
        anchor_fraction=float(config["anchor_fraction"]),
        seed=seed,
    )

    states_path = Path(config["states_path"])
    states_path.parent.mkdir(parents=True, exist_ok=True)
    for path, rows in (
        (states_path, selected),
        (states_path.with_name("all_probed_states.jsonl"), records),
    ):
        path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")

    by_source = {}
    for source in sorted({row["source"] for row in allowed}):
        states = [row for row in allowed if row["source"] == source]
        by_source[source] = {
            "states": len(states),
            "greedy_error_rate": rate([r for r in states if r["greedy_reward"] < 1.0], states),
        }

    def variation(prefix: str) -> dict[str, Any]:
        group = [record for record in records if record["outcome"].startswith(prefix)]
        varied = [record for record in group if record["outcome"].endswith("_with_variation")]
        return {"probed": len(group), "variation_rate": rate(varied, group)}

    report = {
        "adapter_repo": config["sft_adapter_repo"],
        "journeys": int(config["train_journeys"]),
        "visited_states": len(visited),
        "skipped_as_test_suite_states": len(visited) - len(allowed),
        "greedy_error_rate": rate(wrong, allowed),
        "by_source": by_source,
        "variation_when_wrong": variation("wrong"),
        "variation_when_right": variation("right"),
        "selected_states": len(selected),
        "selected_outcomes": dict(Counter(record["outcome"] for record in selected)),
        "states_sha256": _file_hash(states_path),
    }
    states_path.with_name("report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("training/grpo_v3_config.json"))
    parser.add_argument("--journeys", type=int, help="Override for a smaller run")
    parser.add_argument("--states-path", type=Path, help="Override where states are written")
    args = parser.parse_args()
    config = load_config(args.config)
    if args.journeys is not None:
        config["train_journeys"] = args.journeys
    if args.states_path is not None:
        config["states_path"] = str(args.states_path)
    report = collect(config, load_policy(config, config["sft_adapter_repo"]))
    print(json.dumps(report, indent=2))
    if report["selected_states"] < int(config["min_training_states"]):
        print(
            "Too few states with reward variation. If wrong_without_variation is high, the "
            "policy is confidently wrong: add those states to SFT data instead of using GRPO."
        )
        raise SystemExit(2)


if __name__ == "__main__":
    main()
