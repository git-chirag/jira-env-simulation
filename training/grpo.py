"""Environment-backed GRPO for the neutral Jira structured-action policy.

The SFT adapter supplies a schema-aware starting policy. GRPO samples multiple
candidate actions for each neutral state, replays that state in the real Jira
environment, and learns from relative environment rewards without a learned
reward model or paid API.
"""

from __future__ import annotations

import argparse
import json
import os
import random
import sys
from collections import Counter, deque
from pathlib import Path
from typing import Any, Iterable, Sequence


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from experiment_splits import seeds_for_split
from models import JiraTaskAction
from policies import SYSTEM_PROMPT, build_action_payload, normalize_action
from server.jira_environment import JiraTaskEnvironment
from tasks.definitions import TASK_NAMES


REQUIRED_CONFIG_KEYS = {
    "base_model",
    "sft_adapter_repo",
    "output_repo",
    "output_dir",
    "train_split",
    "observation_mode",
    "max_steps",
    "learning_rate",
    "per_device_train_batch_size",
    "gradient_accumulation_steps",
    "num_generations",
    "max_prompt_length",
    "max_completion_length",
    "temperature",
    "top_p",
    "beta",
    "environment_reward_weight",
    "schema_reward_weight",
    "logging_steps",
    "save_steps",
    "warmup_steps",
    "seed",
}
FAILURE_STATE_CONFIG_KEYS = {
    "states_path",
    "min_reward_variation_rate",
    "min_training_states",
    "variation_check_groups",
    "zero_variance_patience",
    "collapse_window",
}
REWARD_MODES = {"dense_environment", "balanced_progress", "priority_progress"}


def load_config(path: Path) -> dict[str, Any]:
    """Load the checked-in experiment and reject unsafe GRPO settings."""

    config = json.loads(path.read_text(encoding="utf-8"))
    missing = REQUIRED_CONFIG_KEYS - set(config)
    if missing:
        raise ValueError(f"GRPO config is missing: {', '.join(sorted(missing))}")
    if config["train_split"] != "train":
        raise ValueError("GRPO must not optimize on validation or test seeds")
    if config["observation_mode"] != "neutral":
        raise ValueError("GRPO must use neutral observations without action hints")
    effective_batch = int(config["per_device_train_batch_size"]) * int(
        config["gradient_accumulation_steps"]
    )
    if effective_batch % int(config["num_generations"]) != 0:
        raise ValueError("Effective batch size must be divisible by num_generations")
    if int(config["max_steps"]) < 1:
        raise ValueError("max_steps must be positive")
    config.setdefault("reward_mode", "dense_environment")
    config.setdefault("repetition_penalty", 1.0)
    config.setdefault("quality_gate_max_zero_reward_std_rate", 1.0)
    if config["reward_mode"] not in REWARD_MODES:
        raise ValueError(f"reward_mode must be one of {', '.join(sorted(REWARD_MODES))}")
    config.setdefault("state_source", "expert_path")
    if config["state_source"] not in {"expert_path", "failure_states"}:
        raise ValueError("state_source must be expert_path or failure_states")
    if config["state_source"] == "expert_path" and "train_episodes_per_task" not in config:
        raise ValueError("GRPO config is missing: train_episodes_per_task")
    if config["state_source"] == "failure_states":
        missing = FAILURE_STATE_CONFIG_KEYS - set(config)
        if missing:
            raise ValueError(f"Failure-state config is missing: {', '.join(sorted(missing))}")
        if not 0.3 <= float(config["min_reward_variation_rate"]) <= 1.0:
            raise ValueError("min_reward_variation_rate must be between 0.3 and 1.0")
    return config


def expert_action_for_environment(env: JiraTaskEnvironment) -> dict[str, Any]:
    """Choose the deterministic transition used only to reconstruct train states."""

    focus = env._select_focus_ticket()
    if focus is None:
        raise RuntimeError("Cannot choose an expert action after episode completion")
    if not focus.assigned_to:
        action_name = "assign_ticket"
    elif focus.status != "in_progress":
        action_name = "start_work"
    else:
        action_name = "resolve_ticket"
    return build_action_payload(action_name, focus.id)


def _advance_with_expert(env: JiraTaskEnvironment, observation) -> Any:
    """Replay one deterministic expert transition to reconstruct a train state."""

    del observation
    return env.step(JiraTaskAction(**expert_action_for_environment(env)))


def build_prompt_rows(
    split: str,
    episodes_per_task: int,
    observation_mode: str = "neutral",
) -> list[dict[str, Any]]:
    """Create prompt-only states; expert actions are never stored as targets."""

    rows: list[dict[str, Any]] = []
    for task_id in TASK_NAMES:
        for seed in seeds_for_split(split, episodes_per_task):
            env = JiraTaskEnvironment()
            observation = env.reset(
                task_id=task_id,
                seed=seed,
                observation_mode=observation_mode,
            )
            state_step = 0
            while not env.state.done:
                rows.append(
                    {
                        "prompt": [
                            {"role": "system", "content": SYSTEM_PROMPT},
                            {"role": "user", "content": observation.text},
                        ],
                        "task_id": task_id,
                        "seed": seed,
                        "state_step": state_step,
                    }
                )
                observation = _advance_with_expert(env, observation)
                state_step += 1
    return rows


def _completion_text(completion: Any) -> str:
    """Accept both standard and conversational completion shapes from TRL."""

    if isinstance(completion, str):
        return completion
    if isinstance(completion, list) and completion:
        final = completion[-1]
        if isinstance(final, dict):
            return str(final.get("content", ""))
    return ""


def filter_prompt_rows_by_length(
    rows: Sequence[dict[str, Any]], tokenizer, max_prompt_length: int
) -> list[dict[str, Any]]:
    """Apply TRL's recommended prompt limit before constructing the dataset."""

    kept: list[dict[str, Any]] = []
    for row in rows:
        token_ids = tokenizer.apply_chat_template(
            row["prompt"],
            tokenize=True,
            add_generation_prompt=True,
            enable_thinking=False,
        )
        if len(token_ids) <= max_prompt_length:
            kept.append(row)
    if not kept:
        raise RuntimeError("Every GRPO prompt exceeded max_prompt_length")
    return kept


def journey_environment(seed: int) -> JiraTaskEnvironment:
    """The environment a seed belongs to: original scenarios or varied journeys.

    For a varied seed, the step allowance and whether results are shown depend on
    the seed alone, so a state can be rebuilt from its seed and actions.
    """

    from tasks.varied_scenarios import VARIED_SEED_RANGES
    from training.varied_journeys import VariedJiraEnvironment

    if not any(seed in seeds for seeds in VARIED_SEED_RANGES.values()):
        return JiraTaskEnvironment()
    rng = random.Random(f"grpo:{seed}")
    return VariedJiraEnvironment(rng.randint(4, 9), show_results=rng.random() < 0.5)


def reconstruct_environment(
    task_id: str,
    seed: int,
    state_step: int,
    observation_mode: str = "neutral",
    prefix_actions: str | Sequence[dict[str, Any]] | None = None,
) -> JiraTaskEnvironment:
    """Rebuild exactly the state associated with one GRPO prompt.

    States off the expert's path carry the actions that led to them (a JSON
    string inside datasets). Without a prefix, the expert is replayed.
    """

    env = journey_environment(int(seed))
    observation = env.reset(
        task_id=task_id,
        seed=int(seed),
        observation_mode=observation_mode,
    )
    if prefix_actions is not None:
        if isinstance(prefix_actions, str):
            prefix_actions = json.loads(prefix_actions)
        if len(prefix_actions) != int(state_step):
            raise ValueError("state_step must equal the number of prefix actions")
        for action in prefix_actions:
            if env.state.done:
                raise ValueError("prefix_actions extend beyond the episode")
            env.step(JiraTaskAction(**action))
        return env
    for _ in range(int(state_step)):
        if env.state.done:
            raise ValueError("state_step extends beyond the reconstructed episode")
        observation = _advance_with_expert(env, observation)
    return env


def jira_environment_reward(
    completions: Sequence[Any],
    task_id: Sequence[str],
    seed: Sequence[int],
    state_step: Sequence[int],
    prefix_actions: Sequence[str] | None = None,
    **_: Any,
) -> list[float]:
    """Score each sampled action through the authoritative transition engine."""

    rewards: list[float] = []
    prefixes = prefix_actions if prefix_actions is not None else [None] * len(completions)
    for completion, task, scenario_seed, step, prefix in zip(
        completions, task_id, seed, state_step, prefixes, strict=True
    ):
        action = normalize_action(_completion_text(completion))
        if action is None:
            rewards.append(0.01)
            continue
        try:
            env = reconstruct_environment(
                task, int(scenario_seed), int(step), prefix_actions=prefix
            )
            result = env.step(JiraTaskAction(**action))
            rewards.append(float(result.reward or 0.01))
        except (TypeError, ValueError):
            rewards.append(0.01)
    return rewards


def schema_reward(completions: Sequence[Any], **_: Any) -> list[float]:
    """Preserve executable JSON while behavior is optimized by the environment."""

    return [
        1.0 if normalize_action(_completion_text(completion)) is not None else 0.0
        for completion in completions
    ]


def balanced_progress_reward(
    completions: Sequence[Any],
    task_id: Sequence[str],
    seed: Sequence[int],
    state_step: Sequence[int],
    prefix_actions: Sequence[str] | None = None,
    **_: Any,
) -> list[float]:
    """Reward state-dependent workflow progress without favoring one stage.

    Successful assignment, start-work, and resolution transitions receive the
    same score. This removes the v1 reward-magnitude bias toward resolution.
    Administrative actions and syntactically valid no-ops receive no reward.
    """

    productive_effects = {"ticket_assigned", "work_started", "ticket_resolved"}
    rewards: list[float] = []
    prefixes = prefix_actions if prefix_actions is not None else [None] * len(completions)
    for completion, task, scenario_seed, step, prefix in zip(
        completions, task_id, seed, state_step, prefixes, strict=True
    ):
        action = normalize_action(_completion_text(completion))
        if action is None:
            rewards.append(0.0)
            continue
        try:
            env = reconstruct_environment(
                task, int(scenario_seed), int(step), prefix_actions=prefix
            )
            result = env.step(JiraTaskAction(**action))
        except (TypeError, ValueError):
            rewards.append(0.0)
            continue
        metadata = dict(result.metadata or {})
        if metadata.get("action_effect") not in productive_effects:
            rewards.append(0.0)
        elif metadata.get("selected_recommended_ticket"):
            rewards.append(1.0)
        else:
            rewards.append(0.5)
    return rewards


def score_priority_progress(env: JiraTaskEnvironment, action: dict[str, Any] | None) -> float:
    """Score one action in ``env`` (which it advances) by visible workflow rules.

    1.0: moves a ticket forward and no more urgent ready ticket was passed over.
    0.5: moves a ticket forward, but out of priority order or while it is blocked.
    0.0: anything else.

    ``balanced_progress`` instead gives 0.5 whenever the target differs from the
    environment's focus ticket, which is the lowest ID among equal priorities.
    The prompt never states that tie-break, so on tied queues it creates reward
    variation that does not reflect a mistake.
    """

    if action is None:
        return 0.0
    target = env._get_ticket(action["ticket_id"])
    # Compare the priorities the prompt shows. The environment's own check uses
    # the priority each ticket arrived with, which the policy cannot see.
    out_of_order = target is not None and (
        env._is_blocked(target)
        or any(
            env.PRIORITY_RANK[ticket.priority] < env.PRIORITY_RANK[target.priority]
            for ticket in env._tickets
            if ticket.status != "resolved" and not env._is_blocked(ticket)
        )
    )
    try:
        result = env.step(JiraTaskAction(**action))
    except (TypeError, ValueError):
        return 0.0
    effect = (result.metadata or {}).get("action_effect")
    if effect not in {"ticket_assigned", "work_started", "ticket_resolved"}:
        return 0.0
    return 0.5 if out_of_order else 1.0


def priority_progress_reward(
    completions: Sequence[Any],
    task_id: Sequence[str],
    seed: Sequence[int],
    state_step: Sequence[int],
    prefix_actions: Sequence[str] | None = None,
    **_: Any,
) -> list[float]:
    """Apply ``score_priority_progress`` to each sampled completion."""

    prefixes = prefix_actions if prefix_actions is not None else [None] * len(completions)
    return [
        score_priority_progress(
            reconstruct_environment(task, int(scenario_seed), int(step), prefix_actions=prefix),
            normalize_action(_completion_text(completion)),
        )
        for completion, task, scenario_seed, step, prefix in zip(
            completions, task_id, seed, state_step, prefixes, strict=True
        )
    ]


class GroupRecorder:
    """Wrap a reward function to log every candidate group and spot a bad run.

    ``stop_reason`` is set when many groups in a row had identical rewards, or
    when recent candidates nearly all use one action the expert uses far less.
    """

    def __init__(
        self,
        reward_func,
        num_generations: int,
        log_path: Path | None = None,
        *,
        patience: int | None = None,
        collapse_window: int | None = None,
    ) -> None:
        self.__name__ = reward_func.__name__
        self._reward_func = reward_func
        self._num_generations = num_generations
        self._log_path = log_path
        self.groups = 0
        self.varied_groups = 0
        self.consecutive_zero_variance = 0
        self.stop_reason: str | None = None
        self._patience = patience
        self._recent: deque[tuple[list[str], str]] = deque(maxlen=collapse_window or 1)
        self._collapse_window = collapse_window

    def _check(self) -> None:
        if self._patience and self.consecutive_zero_variance >= self._patience:
            self.stop_reason = f"{self.consecutive_zero_variance} groups without variation"
        if self._collapse_window and len(self._recent) == self._collapse_window:
            chosen = Counter(name for names, _ in self._recent for name in names)
            name, count = chosen.most_common(1)[0]
            expert_share = sum(expert == name for _, expert in self._recent) / len(self._recent)
            if count / chosen.total() >= 0.9 and expert_share <= 0.6:
                self.stop_reason = f"action collapse to {name}"

    def __call__(self, completions: Sequence[Any], **kwargs: Any) -> list[float]:
        rewards = self._reward_func(completions, **kwargs)
        lines = []
        for start in range(0, len(rewards), self._num_generations):
            stop = start + self._num_generations
            group = rewards[start:stop]
            varied = max(group) != min(group)
            self.groups += 1
            self.varied_groups += varied
            self.consecutive_zero_variance = 0 if varied else self.consecutive_zero_variance + 1
            if self._collapse_window:
                env = reconstruct_environment(
                    kwargs["task_id"][start],
                    int(kwargs["seed"][start]),
                    int(kwargs["state_step"][start]),
                    prefix_actions=kwargs["prefix_actions"][start],
                )
                actions = [normalize_action(_completion_text(c)) for c in completions[start:stop]]
                self._recent.append(
                    (
                        [action["action"] if action else "invalid" for action in actions],
                        expert_action_for_environment(env)["action"],
                    )
                )
            self._check()
            lines.append(
                json.dumps(
                    {
                        "group": self.groups,
                        "task_id": kwargs["task_id"][start],
                        "seed": int(kwargs["seed"][start]),
                        "state_step": int(kwargs["state_step"][start]),
                        "rewards": group,
                        "completions": [_completion_text(c) for c in completions[start:stop]],
                    }
                )
            )
        if self._log_path is not None:
            self._log_path.parent.mkdir(parents=True, exist_ok=True)
            with self._log_path.open("a", encoding="utf-8") as output:
                output.write("\n".join(lines) + "\n")
        return rewards


def _stop_callback(recorder: GroupRecorder):
    """End training as soon as the recorder reports a problem."""

    from transformers import TrainerCallback

    class StopOnBadSignal(TrainerCallback):
        def on_step_end(self, args, state, control, **kwargs):
            if recorder.stop_reason:
                print(f"Stopping: {recorder.stop_reason}")
                control.should_training_stop = True
            return control

    return StopOnBadSignal()


def _trainable_parameter_dtypes(model, torch_module) -> dict[str, int]:
    """Keep small LoRA gradients in FP32 for Colab GradScaler compatibility."""

    dtypes: dict[str, int] = {}
    for parameter in model.parameters():
        if parameter.requires_grad:
            if parameter.dtype in {torch_module.float16, torch_module.bfloat16}:
                parameter.data = parameter.data.float()
            name = str(parameter.dtype).replace("torch.", "")
            dtypes[name] = dtypes.get(name, 0) + parameter.numel()
    if set(dtypes) != {"float32"}:
        raise RuntimeError(f"Unexpected trainable parameter dtypes: {dtypes}")
    return dtypes


def _disable_unused_trl_integrations() -> None:
    """Keep broken optional Colab packages from blocking GRPOTrainer imports.

    TRL 0.26.2 caches optional-package availability before importing its shared
    callbacks module. Some Colab images expose metadata for Weave or MergeKit
    without an importable package. This project uses neither callback, so mark
    both integrations unavailable before importing the pinned trainer.
    """

    import trl.import_utils as trl_import_utils

    trl_import_utils._weave_available = False
    trl_import_utils._mergekit_available = False


def _ensure_trl_model_compatibility(model) -> None:
    """Restore the warning registry expected by TRL on newer model classes."""

    try:
        model.warnings_issued
    except AttributeError:
        model.warnings_issued = {}


def _remote_resume_checkpoint(config: dict[str, Any], token: str) -> Path | None:
    """Download the Hub's latest resumable checkpoint after a Colab restart."""

    from huggingface_hub import HfApi, snapshot_download

    api = HfApi(token=token)
    try:
        files = api.list_repo_files(config["output_repo"], repo_type="model")
    except Exception:
        return None
    if "last-checkpoint/trainer_state.json" not in files:
        return None
    output_dir = Path(config["output_dir"])
    snapshot_download(
        repo_id=config["output_repo"],
        repo_type="model",
        allow_patterns=["last-checkpoint/*"],
        local_dir=output_dir,
        token=token,
    )
    return output_dir / "last-checkpoint"


def run_training(
    config: dict[str, Any],
    *,
    push_to_hub: bool = True,
    resume_from_hub: bool = False,
    allow_cpu: bool = False,
) -> dict[str, Any]:
    """Train the existing SFT adapter with online grouped environment rewards.

    With ``state_source: failure_states`` the starting policy is first sampled
    on the training states, and training is refused unless enough groups show
    reward variation.
    """

    import torch
    from datasets import Dataset
    from huggingface_hub import HfApi, login
    from peft import PeftModel, prepare_model_for_kbit_training
    from transformers import AutoTokenizer
    from transformers.trainer_utils import get_last_checkpoint

    _disable_unused_trl_integrations()
    from trl import GRPOConfig, GRPOTrainer

    token = os.getenv("HF_TOKEN")
    if not token and (push_to_hub or resume_from_hub):
        raise RuntimeError("HF_TOKEN is missing. Add it through Colab Secrets.")
    use_cuda = torch.cuda.is_available()
    if not use_cuda and not allow_cpu:
        raise RuntimeError("A CUDA GPU is required. Select a GPU Colab runtime.")
    if token:
        login(token=token, add_to_git_credential=False)
    if push_to_hub:
        HfApi(token=token).create_repo(
            repo_id=config["output_repo"],
            repo_type="model",
            private=False,
            exist_ok=True,
        )

    failure_states = config["state_source"] == "failure_states"
    if failure_states:
        from training.failure_states import load_training_states

        rows = load_training_states(Path(config["states_path"]), config)
    else:
        rows = build_prompt_rows(
            config["train_split"],
            int(config["train_episodes_per_task"]),
            config["observation_mode"],
        )
    tokenizer = AutoTokenizer.from_pretrained(config["base_model"], token=token)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "left"
    filtered_rows = filter_prompt_rows_by_length(
        rows, tokenizer, int(config["max_prompt_length"])
    )
    if len(filtered_rows) != len(rows):
        print(f"Filtered {len(rows) - len(filtered_rows)} overlong GRPO prompts")
    dataset = Dataset.from_list(filtered_rows)

    from training.failure_states import load_base_model

    base = load_base_model(config)
    base.config.use_cache = False
    if use_cuda:
        base = prepare_model_for_kbit_training(base, use_gradient_checkpointing=True)
    model = PeftModel.from_pretrained(
        base,
        config["sft_adapter_repo"],
        token=token,
        is_trainable=True,
    )
    _ensure_trl_model_compatibility(model)
    print(f"GRPO prompt states: {len(filtered_rows)}")

    variation_check: dict[str, Any] | None = None
    if failure_states:
        from training.failure_states import TextSampler, check_reward_variation

        variation_check = check_reward_variation(
            filtered_rows, TextSampler(model, tokenizer, config), config
        )
        print(json.dumps({"reward_variation_check": variation_check}, indent=2))
        output_dir = Path(config["output_dir"])
        output_dir.mkdir(parents=True, exist_ok=True)
        (output_dir / "reward_variation_check.json").write_text(
            json.dumps(variation_check, indent=2), encoding="utf-8"
        )
        if not variation_check["passed"]:
            print("REWARD VARIATION CHECK FAILED: training was not started.")
            return {
                "variation_check": variation_check,
                "quality_gate": {"passed": False, "stage": "reward_variation_check"},
            }

    args = GRPOConfig(
        output_dir=config["output_dir"],
        max_steps=int(config["max_steps"]),
        learning_rate=float(config["learning_rate"]),
        per_device_train_batch_size=int(config["per_device_train_batch_size"]),
        gradient_accumulation_steps=int(config["gradient_accumulation_steps"]),
        num_generations=int(config["num_generations"]),
        max_completion_length=int(config["max_completion_length"]),
        temperature=float(config["temperature"]),
        top_p=float(config["top_p"]),
        repetition_penalty=float(config["repetition_penalty"]),
        beta=float(config["beta"]),
        reward_weights=(
            [1.0]
            if config["reward_mode"] != "dense_environment"
            else [
                float(config["environment_reward_weight"]),
                float(config["schema_reward_weight"]),
            ]
        ),
        loss_type="dr_grpo",
        scale_rewards="none",
        gradient_checkpointing=use_cuda,
        gradient_checkpointing_kwargs={"use_reentrant": False},
        optim="paged_adamw_8bit" if use_cuda else "adamw_torch",
        use_cpu=not use_cuda,
        # The base remains 4-bit/FP16, but disabling Trainer AMP avoids an
        # unsupported GradScaler path when PEFT produces BF16 adapter grads.
        fp16=False,
        bf16=False,
        warmup_steps=int(config["warmup_steps"]),
        logging_steps=int(config["logging_steps"]),
        logging_first_step=True,
        save_strategy="steps",
        save_steps=int(config["save_steps"]),
        save_total_limit=2,
        remove_unused_columns=False,
        report_to="none",
        log_completions=True,
        num_completions_to_print=4,
        chat_template_kwargs={"enable_thinking": False},
        seed=int(config["seed"]),
        push_to_hub=push_to_hub,
        hub_model_id=config["output_repo"] if push_to_hub else None,
        hub_strategy="checkpoint",
        hub_always_push=True,
    )
    recorder: GroupRecorder | None = None
    callbacks = []
    if config["reward_mode"] == "dense_environment":
        reward_funcs = [jira_environment_reward, schema_reward]
    else:
        recorder = GroupRecorder(
            priority_progress_reward
            if config["reward_mode"] == "priority_progress"
            else balanced_progress_reward,
            int(config["num_generations"]),
            Path(config["output_dir"]) / "candidate_groups.jsonl",
            patience=int(config["zero_variance_patience"]) if failure_states else None,
            collapse_window=int(config["collapse_window"]) if failure_states else None,
        )
        reward_funcs = [recorder]
        if failure_states:
            callbacks.append(_stop_callback(recorder))
    trainer = GRPOTrainer(
        model=model,
        reward_funcs=reward_funcs,
        args=args,
        train_dataset=dataset,
        processing_class=tokenizer,
        callbacks=callbacks,
    )
    # Trainer construction can alter trainable PEFT parameters, so enforce the
    # safe dtype afterwards, before the optimizer is created by train().
    trainable_dtypes = _trainable_parameter_dtypes(trainer.model, torch)
    print(f"Post-trainer trainable adapter dtypes: {trainable_dtypes}")

    output_dir = Path(config["output_dir"])
    local_checkpoint = get_last_checkpoint(str(output_dir)) if output_dir.exists() else None
    resume_checkpoint: str | None = local_checkpoint
    if resume_checkpoint is None and resume_from_hub:
        remote = _remote_resume_checkpoint(config, token)
        resume_checkpoint = str(remote) if remote else None
    if resume_checkpoint:
        print(f"Resuming GRPO from {resume_checkpoint}")

    train_metrics = trainer.train(resume_from_checkpoint=resume_checkpoint).metrics
    trainer.save_model(config["output_dir"])
    tokenizer.save_pretrained(config["output_dir"])
    trainer.save_metrics("train", train_metrics)
    trainer.save_state()
    if push_to_hub:
        trainer.create_model_card(
            model_name="JiraRL Qwen3-0.6B GRPO",
            dataset_name="Procedural neutral Jira environment states",
            tags=["jira", "agents", "grpo", "openenv", "qlora"],
        )
        trainer.push_to_hub(commit_message="Complete environment-backed Jira GRPO")

    from training.analyze_rollouts import summarize_trainer_state

    training_signal = summarize_trainer_state({"log_history": trainer.state.log_history})
    zero_std_limit = float(config["quality_gate_max_zero_reward_std_rate"])
    quality_gate = {
        "max_zero_reward_std_rate": zero_std_limit,
        "stopped_early": recorder.stop_reason if recorder is not None else None,
        "passed": training_signal["zero_reward_std_rate"] <= zero_std_limit
        and (recorder is None or recorder.stop_reason is None),
    }
    summary = {
        "base_model": config["base_model"],
        "sft_adapter_repo": config["sft_adapter_repo"],
        "output_repo": config["output_repo"],
        "observation_mode": config["observation_mode"],
        "prompt_states": len(filtered_rows),
        "num_generations": int(config["num_generations"]),
        "max_steps": int(config["max_steps"]),
        "reward_functions": {
            "mode": config["reward_mode"],
            "environment": float(config["environment_reward_weight"]),
            "schema": float(config["schema_reward_weight"]),
        },
        "train_metrics": train_metrics,
        "training_signal": training_signal,
        "state_source": config["state_source"],
        "variation_check": variation_check,
        "group_variation_rate": (
            round(recorder.varied_groups / recorder.groups, 6)
            if recorder is not None and recorder.groups
            else None
        ),
        "quality_gate": quality_gate,
        "resumed_from": resume_checkpoint,
    }
    summary_path = output_dir / "grpo_experiment_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2, default=float), encoding="utf-8")
    if push_to_hub:
        HfApi(token=token).upload_file(
            path_or_fileobj=summary_path,
            path_in_repo="grpo_experiment_summary.json",
            repo_id=config["output_repo"],
            repo_type="model",
            commit_message="Add GRPO experiment summary",
        )
    print(json.dumps(summary, indent=2, default=float))
    if not quality_gate["passed"]:
        print(
            "QUALITY GATE FAILED: too many prompt groups had identical rewards, or the "
            "run was stopped early. Do not scale this run."
        )
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("training/grpo_config.json"))
    parser.add_argument("--max-steps", type=int, help="Override steps for a smoke test")
    parser.add_argument("--output-dir", type=Path, help="Override local output directory")
    parser.add_argument("--states-path", type=Path, help="Override collected states file")
    parser.add_argument("--no-push", action="store_true", help="Keep a smoke test local")
    parser.add_argument(
        "--resume-from-hub",
        action="store_true",
        help="Restore the Hub last-checkpoint after a Colab restart",
    )
    parser.add_argument(
        "--allow-cpu",
        action="store_true",
        help="Train on CPU; slow, for small local checks",
    )
    args = parser.parse_args()
    config = load_config(args.config)
    if args.max_steps is not None:
        if args.max_steps < 1:
            parser.error("--max-steps must be positive")
        config["max_steps"] = args.max_steps
    if args.output_dir is not None:
        config["output_dir"] = str(args.output_dir)
    if args.states_path is not None:
        config["states_path"] = str(args.states_path)
    summary = run_training(
        config,
        push_to_hub=not args.no_push,
        resume_from_hub=args.resume_from_hub,
        allow_cpu=args.allow_cpu,
    )
    if not summary["quality_gate"]["passed"]:
        raise SystemExit(2)


if __name__ == "__main__":
    main()
