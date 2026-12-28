"""Collect training states where the SFT policy makes mistakes.

GRPO only learns from a prompt when its sampled candidates earn different
rewards. The SFT policy is already perfect on the expert's own path, so this
module looks elsewhere:

1. Leave the expert path with legal but unhelpful detours, on train seeds only.
2. Ask the SFT policy for one greedy and several sampled actions per state.
3. Keep states where the rewards differ, preferring those it gets wrong.
4. Follow the policy's own mistakes one action further and probe again.

States are stored as the actions that reach them, so rewards still come from
replaying the real environment. Which states vary is estimated again with fresh
samples before training, because the probe that selected them is biased upward.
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

from experiment_splits import SPLIT_RANGES, seeds_for_split
from models import JiraTaskAction
from policies import SYSTEM_PROMPT, build_action_payload, normalize_action
from server.jira_environment import JiraTaskEnvironment
from tasks.definitions import TASK_NAMES
from training.grpo import (
    expert_action_for_environment,
    load_config,
    reconstruct_environment,
    score_priority_progress,
)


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

    def _generate(self, prompts, count: int, **options: Any) -> list[list[str]]:
        import torch

        was_training = self._model.training
        self._model.eval()
        texts = [
            self._tokenizer.apply_chat_template(
                prompt, tokenize=False, add_generation_prompt=True, enable_thinking=False
            )
            for prompt in prompts
        ]
        answers: list[list[str]] = []
        for start in range(0, len(texts), self._batch_size):
            encoded = self._tokenizer(
                texts[start : start + self._batch_size],
                return_tensors="pt",
                padding=True,
                padding_side="left",
                add_special_tokens=False,
            ).to(self._model.device)
            with torch.inference_mode():
                output = self._model.generate(
                    input_ids=encoded["input_ids"],
                    attention_mask=encoded["attention_mask"],
                    max_new_tokens=int(self._config["max_completion_length"]),
                    num_return_sequences=count,
                    pad_token_id=self._tokenizer.pad_token_id,
                    use_cache=True,
                    **options,
                )
            decoded = self._tokenizer.batch_decode(
                output[:, encoded["input_ids"].shape[1] :], skip_special_tokens=True
            )
            answers.extend(
                [text.strip() for text in decoded[i : i + count]]
                for i in range(0, len(decoded), count)
            )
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
        return self._generate(
            prompts,
            count,
            do_sample=True,
            temperature=float(self._config["temperature"]),
            top_p=float(self._config["top_p"]),
            top_k=0,
            repetition_penalty=float(self._config["repetition_penalty"]),
        )


def load_base_model(config: dict[str, Any]):
    """Load the base model with the 4-bit weights the SFT adapter was trained on.

    Without CUDA the weights are rounded to 4-bit and expanded again. Loading
    them unrounded changes the policy: it then disagrees with the published GPU
    decisions on states it handled correctly.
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
    if use_cuda:
        return quantized

    from bitsandbytes.functional import dequantize_4bit

    model = AutoModelForCausalLM.from_pretrained(config["base_model"], token=token, dtype=dtype)
    replaced = 0
    for name, module in quantized.named_modules():
        if type(module).__name__ == "Linear4bit":
            weight = dequantize_4bit(module.weight.data, module.weight.quant_state)
            model.get_submodule(name).weight.data = weight.to(dtype)
            replaced += 1
    if not replaced:
        raise RuntimeError("No 4-bit layers were found to convert")
    return model


def load_policy(config: dict[str, Any], adapter_repo: str) -> TextSampler:
    """Load a LoRA policy for inference on CUDA, Apple silicon, or CPU."""

    import torch
    from peft import PeftModel
    from transformers import AutoTokenizer

    token = os.getenv("HF_TOKEN") or None
    tokenizer = AutoTokenizer.from_pretrained(config["base_model"], token=token)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    model = PeftModel.from_pretrained(load_base_model(config), adapter_repo, token=token)
    if not torch.cuda.is_available() and torch.backends.mps.is_available():
        model.to("mps")
    model.eval()
    return TextSampler(model, tokenizer, config)


def _remaining_expert_steps(env: JiraTaskEnvironment) -> int:
    return sum(
        1 + (not ticket.assigned_to) + (ticket.status != "in_progress")
        for ticket in env._tickets
        if ticket.status != "resolved"
    )


def is_recoverable(env: JiraTaskEnvironment) -> bool:
    """Whether the episode can still be completed within its step budget."""

    if env.state.done:
        return False
    return _remaining_expert_steps(env) <= env.state.max_steps - env.state.step


def _detour(env: JiraTaskEnvironment, rng: random.Random) -> tuple[str, dict[str, Any]] | None:
    """Pick a legal action the expert would not take in this state."""

    options: dict[str, list[dict[str, Any]]] = {
        "out_of_order_progress": [],
        "priority_change": [],
        "failed_action": [],
    }
    focus = env._select_focus_ticket()
    for ticket in env._tickets:
        if ticket.status == "resolved":
            continue
        blocked = env._is_blocked(ticket)
        if not ticket.assigned_to:
            legal, premature = "assign_ticket", "start_work"
        elif ticket.status == "open":
            legal, premature = "start_work", "resolve_ticket"
        else:
            legal, premature = "resolve_ticket", "start_work"
        if ticket.id != focus.id and (legal == "assign_ticket" or not blocked):
            options["out_of_order_progress"].append(build_action_payload(legal, ticket.id))
        options["failed_action"].append(build_action_payload(premature, ticket.id))
        options["priority_change"].extend(
            {
                "action": "change_priority",
                "ticket_id": ticket.id,
                "priority": priority,
                "reason": "Triage review.",
            }
            for priority in ("low", "medium", "high")
            if priority != ticket.priority
        )
    available = [name for name, actions in options.items() if actions]
    if not available:
        return None
    kind = rng.choice(available)
    return kind, rng.choice(options[kind])


def make_row(
    task_id: str, seed: int, prefix: Sequence[dict[str, Any]], source: str
) -> dict[str, Any] | None:
    """Build one prompt row, or None if the state is finished or unrecoverable."""

    env = JiraTaskEnvironment()
    observation = env.reset(task_id=task_id, seed=seed, observation_mode="neutral")
    for action in prefix:
        if env.state.done:
            return None
        observation = env.step(JiraTaskAction(**action))
    if not is_recoverable(env):
        return None
    return {
        "prompt": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": observation.text},
        ],
        "task_id": task_id,
        "seed": seed,
        "state_step": len(prefix),
        "prefix_actions": json.dumps(list(prefix), separators=(",", ":")),
        "source": source,
    }


def generate_candidate_states(
    split: str, episodes_per_task: int, *, states_per_episode: int, detour_probability: float,
    seed: int,
) -> list[dict[str, Any]]:
    """Sample recoverable states that lie off the expert's path.

    Every returned state follows at least one detour. ``states_per_episode``
    caps how many come from one scenario so no single queue dominates.
    """

    rows: list[dict[str, Any]] = []
    for task_id in TASK_NAMES:
        for scenario_seed in seeds_for_split(split, episodes_per_task):
            rng = random.Random(f"{seed}:{split}:{task_id}:{scenario_seed}")
            env = JiraTaskEnvironment()
            env.reset(task_id=task_id, seed=scenario_seed, observation_mode="neutral")
            prefix: list[dict[str, Any]] = []
            source: str | None = None
            found: list[dict[str, Any]] = []
            while not env.state.done:
                action = expert_action_for_environment(env)
                if rng.random() < detour_probability:
                    detour = _detour(env, rng)
                    if detour is not None:
                        source, action = detour
                env.step(JiraTaskAction(**action))
                prefix.append(action)
                if source is None:
                    continue
                row = make_row(task_id, scenario_seed, prefix, source)
                if row is None:
                    break
                found.append(row)
            rows.extend(rng.sample(found, min(states_per_episode, len(found))))
    return rows


def score_text(row: dict[str, Any], text: str) -> float:
    env = reconstruct_environment(
        row["task_id"], row["seed"], row["state_step"], prefix_actions=row["prefix_actions"]
    )
    return score_priority_progress(env, normalize_action(text))


def probe_states(
    rows: Sequence[dict[str, Any]], sampler: Sampler, *, samples: int, seed: int
) -> list[dict[str, Any]]:
    """Record the policy's greedy action and sampled rewards for every state."""

    prompts = [row["prompt"] for row in rows]
    greedy = sampler.greedy(prompts)
    sampled = sampler.sample(prompts, samples, seed)
    records = []
    for row, text, group in zip(rows, greedy, sampled, strict=True):
        rewards = [score_text(row, candidate) for candidate in group]
        greedy_reward = score_text(row, text)
        varied = max(rewards) != min(rewards)
        if greedy_reward < 1.0:
            outcome = "wrong_with_variation" if varied else "wrong_without_variation"
        else:
            outcome = "right_with_variation" if varied else "right_without_variation"
        records.append(
            {
                **row,
                "greedy": text,
                "greedy_reward": greedy_reward,
                "sample_rewards": rewards,
                "outcome": outcome,
            }
        )
    return records


def follow_mistakes(records: Sequence[dict[str, Any]]) -> list[dict[str, Any]]:
    """Return the states the policy reaches by its own wrong greedy actions."""

    rows = []
    for record in records:
        action = normalize_action(record["greedy"])
        if record["greedy_reward"] >= 1.0 or action is None:
            continue
        prefix = [*json.loads(record["prefix_actions"]), action]
        row = make_row(record["task_id"], record["seed"], prefix, "after_policy_mistake")
        if row is not None:
            rows.append(row)
    return rows


def select_training_states(
    records: Sequence[dict[str, Any]], *, max_states: int, anchor_fraction: float, seed: int
) -> list[dict[str, Any]]:
    """Keep varied states, wrong ones first, plus a few solved ones as anchors.

    Anchors give no gradient while the policy still solves them. They only act
    if training starts to break behavior the SFT policy already had.
    """

    rng = random.Random(seed)
    unique = list({(r["task_id"], r["seed"], r["prefix_actions"]): r for r in records}.values())
    rng.shuffle(unique)
    by_outcome: dict[str, list[dict[str, Any]]] = {}
    for record in unique:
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
    if any(row["seed"] not in SPLIT_RANGES["train"] for row in rows):
        raise RuntimeError("Training states must come from train seeds only")
    if not rows:
        raise RuntimeError("No state produced reward variation; there is nothing for GRPO to learn")
    return rows


def collect(config: dict[str, Any], sampler: Sampler) -> dict[str, Any]:
    """Generate, probe, and select states, then write them with a report."""

    seed = int(config["seed"])
    samples = int(config["probe_samples"])
    candidates = generate_candidate_states(
        config["train_split"],
        int(config["train_episodes_per_task"]),
        states_per_episode=int(config["states_per_episode"]),
        detour_probability=float(config["detour_probability"]),
        seed=seed,
    )
    records = probe_states(candidates, sampler, samples=samples, seed=seed)
    followed = follow_mistakes(records)
    if followed:
        records += probe_states(followed, sampler, samples=samples, seed=seed + 2)
    selected = select_training_states(
        records,
        max_states=int(config["max_training_states"]),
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

    outcomes = Counter(record["outcome"] for record in records)
    by_source: dict[str, dict[str, Any]] = {}
    for source in sorted({record["source"] for record in records}):
        group = [record for record in records if record["source"] == source]
        by_source[source] = {
            "states": len(group),
            "greedy_error_rate": round(sum(r["greedy_reward"] < 1.0 for r in group) / len(group), 6),
            "variation_rate": round(
                sum(r["outcome"].endswith("with_variation") for r in group) / len(group), 6
            ),
        }
    report = {
        "adapter_repo": config["sft_adapter_repo"],
        "split": config["train_split"],
        "probe_samples": samples,
        "probed_states": len(records),
        "outcomes": dict(outcomes),
        "by_source": by_source,
        "selected_states": len(selected),
        "selected_outcomes": dict(Counter(record["outcome"] for record in selected)),
        "states_sha256": _file_hash(states_path),
    }
    states_path.with_name("report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("training/grpo_v3_config.json"))
    parser.add_argument("--episodes-per-task", type=int, help="Override for a smaller run")
    parser.add_argument("--states-path", type=Path, help="Override where states are written")
    args = parser.parse_args()
    config = load_config(args.config)
    if args.episodes_per_task is not None:
        config["train_episodes_per_task"] = args.episodes_per_task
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
