"""Run a trained LoRA policy through complete held-out Jira episodes.

This is the bridge between one-step imitation metrics and reinforcement
learning. The policy sees only the current observation, generates one action,
and then receives the next state and reward from the authoritative environment.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
from typing import Any, Iterable, Sequence


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from experiment_splits import seeds_for_split
from policies import PolicyDecision, SYSTEM_PROMPT, normalize_action
from rollouts import EpisodeRollout, collect_episode
from tasks.definitions import TASK_NAMES


REQUIRED_CONFIG_KEYS = {
    "base_model",
    "adapter_repo",
    "upload_repo",
    "output_dir",
    "split",
    "observation_mode",
    "episodes_per_task",
    "max_input_length",
    "max_new_tokens",
    "seed",
}


def load_config(path: Path) -> dict[str, Any]:
    """Load settings and protect the final benchmark from split mistakes."""

    config = json.loads(path.read_text(encoding="utf-8"))
    missing = REQUIRED_CONFIG_KEYS - set(config)
    if missing:
        raise ValueError(f"Rollout config is missing: {', '.join(sorted(missing))}")
    if config["split"] != "test":
        raise ValueError("Final SFT rollouts must use the untouched test split")
    if config["observation_mode"] != "neutral":
        raise ValueError("The diagnostic rollout must remove guided observations")
    for key in ("episodes_per_task", "max_input_length", "max_new_tokens"):
        if int(config[key]) < 1:
            raise ValueError(f"{key} must be positive")
    config.setdefault("policy_name", "qwen3_0.6b_sft")
    config.setdefault(
        "upload_path", f"evaluation/sft-environment-rollouts-{config['observation_mode']}"
    )
    config.setdefault("progress_label", "Running SFT episodes")
    config.setdefault("upload_commit_message", "Add held-out SFT environment rollouts")
    return config


def aggregate_rollouts(rollouts: Iterable[EpisodeRollout]) -> dict[str, Any]:
    """Compute episode-level metrics overall and separately by difficulty."""

    materialized = list(rollouts)
    if not materialized:
        raise ValueError("Cannot aggregate empty rollouts")

    def metrics(rows: list[EpisodeRollout]) -> dict[str, float | int]:
        total_steps = sum(len(row.steps) for row in rows)
        return {
            "episodes": len(rows),
            "completion_rate": round(sum(row.completed for row in rows) / len(rows), 6),
            "mean_episode_return": round(
                sum(row.total_reward for row in rows) / len(rows), 6
            ),
            "invalid_action_rate": round(
                sum(row.invalid_actions for row in rows) / max(1, total_steps), 6
            ),
            "mean_steps": round(total_steps / len(rows), 6),
        }

    return {
        **metrics(materialized),
        "by_task": {
            task_id: metrics([row for row in materialized if row.task_id == task_id])
            for task_id in TASK_NAMES
        },
    }


class QuantizedSFTPolicy:
    """Deterministic Qwen-plus-LoRA policy implementing the shared Policy API."""

    def __init__(self, config: dict[str, Any], token: str | None) -> None:
        import torch
        from peft import PeftModel
        from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

        self._torch = torch
        self.name = str(config["policy_name"])
        self._max_input_length = int(config["max_input_length"])
        self._max_new_tokens = int(config["max_new_tokens"])
        self._tokenizer = AutoTokenizer.from_pretrained(config["base_model"], token=token)
        if self._tokenizer.pad_token is None:
            self._tokenizer.pad_token = self._tokenizer.eos_token

        # The adapters were trained on 4-bit weights and change their answers on
        # full-precision ones, so every device must start from the same NF4 model.
        device = config.get("device", "cuda")
        dtype = torch.float16 if device == "cuda" else torch.float32
        base = AutoModelForCausalLM.from_pretrained(
            config["base_model"],
            token=token,
            quantization_config=BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_quant_type="nf4",
                bnb_4bit_use_double_quant=True,
                bnb_4bit_compute_dtype=dtype,
            ),
            device_map="auto" if device == "cuda" else {"": "cpu"},
            dtype=dtype,
        )
        if device != "cuda":
            # Unpack the rounded weights: same values as 4-bit, but ordinary
            # layers that run faster on CPU and can move to Apple's GPU.
            base = base.dequantize().to(device=device, dtype=dtype)
        # A null adapter evaluates the untouched base model with the same loader.
        self._model = (
            PeftModel.from_pretrained(base, config["adapter_repo"], token=token)
            if config["adapter_repo"]
            else base
        )
        self._model.eval()
        self._last_decision: tuple[str, PolicyDecision] | None = None

    def decide(
        self, observation: str, history: Sequence[dict[str, Any]]
    ) -> PolicyDecision:
        """Generate one unassisted action from the current environment state."""

        del history  # SFT examples contain current state rather than trajectory history.
        # Rejected output leaves the state, and so the prompt, unchanged. Decoding
        # is greedy, so generating again would only repeat the same answer.
        if self._last_decision is None or self._last_decision[0] != observation:
            self._last_decision = (observation, self._generate_decision(observation))
        return self._last_decision[1]

    def _generate_decision(self, observation: str) -> PolicyDecision:
        prompt = self._tokenizer.apply_chat_template(
            [
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": observation},
            ],
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=False,
        )
        encoded = self._tokenizer(
            prompt,
            return_tensors="pt",
            truncation=True,
            max_length=self._max_input_length,
        ).to(self._model.device)
        with self._torch.inference_mode():
            output = self._model.generate(
                **encoded,
                do_sample=False,
                max_new_tokens=self._max_new_tokens,
                pad_token_id=self._tokenizer.pad_token_id,
                eos_token_id=self._tokenizer.eos_token_id,
            )
        generated = output[0, encoded["input_ids"].shape[1] :]
        raw = self._tokenizer.decode(generated, skip_special_tokens=True).strip()
        action = normalize_action(raw)
        if action is None:
            return PolicyDecision(None, raw_response=raw, error="invalid_action_schema")
        return PolicyDecision(action, raw_response=raw)


def _write_rollouts(path: Path, rollouts: list[EpisodeRollout]) -> None:
    with path.open("w", encoding="utf-8") as output:
        for rollout in rollouts:
            output.write(json.dumps(rollout.to_dict(), ensure_ascii=False) + "\n")


def run_evaluation(config: dict[str, Any]) -> dict[str, Any]:
    """Load the adapter once, collect held-out episodes, and upload results."""

    import torch
    from huggingface_hub import HfApi, login
    from tqdm.auto import tqdm
    from transformers import set_seed

    token = os.getenv("HF_TOKEN")
    if not token:
        raise RuntimeError("HF_TOKEN is missing. Add it through Colab Secrets.")
    if not torch.cuda.is_available():
        raise RuntimeError("A CUDA GPU is required. Select a GPU Colab runtime.")

    login(token=token, add_to_git_credential=False)
    set_seed(int(config["seed"]))
    policy = QuantizedSFTPolicy(config, token)
    episode_specs = [
        (task_id, scenario_seed)
        for task_id in TASK_NAMES
        for scenario_seed in seeds_for_split(
            config["split"], int(config["episodes_per_task"])
        )
    ]
    rollouts = [
        collect_episode(
            policy,
            task_id,
            scenario_seed,
            observation_mode=config["observation_mode"],
        )
        for task_id, scenario_seed in tqdm(
            episode_specs, desc=str(config["progress_label"])
        )
    ]
    summary = {
        "policy": policy.name,
        "base_model": config["base_model"],
        "adapter_repo": config["adapter_repo"],
        "split": config["split"],
        "observation_mode": config["observation_mode"],
        **aggregate_rollouts(rollouts),
    }

    output_dir = Path(config["output_dir"])
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    _write_rollouts(output_dir / "rollouts.jsonl", rollouts)
    HfApi(token=token).upload_folder(
        folder_path=output_dir,
        path_in_repo=config["upload_path"],
        repo_id=config["upload_repo"],
        repo_type="model",
        commit_message=config["upload_commit_message"],
    )
    print(json.dumps(summary, indent=2))
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--config", type=Path, default=Path("training/sft_rollout_config.json")
    )
    args = parser.parse_args()
    run_evaluation(load_config(args.config))


if __name__ == "__main__":
    main()
