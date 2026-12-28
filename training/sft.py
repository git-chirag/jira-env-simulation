"""QLoRA supervised fine-tuning for the Jira structured-action policy.

This script is intentionally independent of FastAPI and OpenEnv. SFT only needs
the uploaded expert demonstrations; environment interaction returns during
episode evaluation and GRPO. Heavy ML imports stay inside ``run_training`` so
configuration tests can run on laptops without the Colab training stack.
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
from typing import Any


REQUIRED_CONFIG_KEYS = {
    "base_model",
    "dataset_repo",
    "output_repo",
    "output_dir",
    "max_length",
    "num_train_epochs",
    "learning_rate",
    "per_device_train_batch_size",
    "per_device_eval_batch_size",
    "gradient_accumulation_steps",
    "logging_steps",
    "eval_steps",
    "save_steps",
    "warmup_ratio",
    "lora_rank",
    "lora_alpha",
    "lora_dropout",
    "seed",
}


def load_config(path: Path) -> dict[str, Any]:
    """Load the checked-in experiment config and reject incomplete runs early."""
    config = json.loads(path.read_text(encoding="utf-8"))
    missing = REQUIRED_CONFIG_KEYS - set(config)
    if missing:
        raise ValueError(f"Training config is missing: {', '.join(sorted(missing))}")
    if int(config["max_length"]) < 256:
        raise ValueError("max_length is too small for Jira observations")
    if int(config["num_train_epochs"]) < 1:
        raise ValueError("num_train_epochs must be at least one")
    return config


def _to_prompt_completion(
    example: dict[str, Any],
    require_neutral_observations: bool = False,
) -> dict[str, Any]:
    """Separate context and target so loss is applied to the expert action only."""
    messages = example["messages"]
    if [message["role"] for message in messages] != ["system", "user", "assistant"]:
        raise ValueError("Expected system, user, assistant message order")
    if 'Example: {"action":' in messages[1]["content"]:
        raise ValueError("Dataset contains the removed target-specific action example")
    if require_neutral_observations and any(
        marker in messages[1]["content"]
        for marker in ("Recommended focus:", "The best next move", "The next move should")
    ):
        raise ValueError("Neutral SFT dataset contains a leaked next-action hint")
    return {"prompt": messages[:2], "completion": messages[2:]}


def dataset_files(config: dict[str, Any]) -> dict[str, str] | None:
    """Local split files when the config names a folder, otherwise use the Hub."""

    if not config.get("dataset_dir"):
        return None
    folder = Path(config["dataset_dir"])
    files = {split: folder / f"{split}.jsonl" for split in ("train", "validation", "test")}
    missing = [str(path) for path in files.values() if not path.is_file()]
    if missing:
        raise FileNotFoundError(f"Generate the dataset first; missing {', '.join(missing)}")
    return {split: str(path) for split, path in files.items()}


def _remote_resume_checkpoint(config: dict[str, Any], token: str) -> str | None:
    """Download the newest full checkpoint, including optimizer state, if any."""

    from huggingface_hub import HfApi, snapshot_download

    files = HfApi(token=token).list_repo_files(config["output_repo"], repo_type="model")
    if "last-checkpoint/trainer_state.json" not in files:
        return None
    snapshot_download(
        repo_id=config["output_repo"],
        repo_type="model",
        allow_patterns=["last-checkpoint/*"],
        local_dir=config["output_dir"],
        token=token,
    )
    return str(Path(config["output_dir"]) / "last-checkpoint")


def run_training(config: dict[str, Any], resume_from_hub: bool = False) -> None:
    """Load data/model, train LoRA parameters, evaluate, and push the adapter."""
    import torch
    from datasets import load_dataset
    from huggingface_hub import HfApi, login
    from peft import LoraConfig, prepare_model_for_kbit_training
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
    from trl import SFTConfig, SFTTrainer

    token = os.getenv("HF_TOKEN")
    if not token:
        raise RuntimeError("HF_TOKEN is missing. Add it through Colab Secrets.")
    if not torch.cuda.is_available():
        raise RuntimeError("A CUDA GPU is required. Select a GPU Colab runtime.")

    login(token=token, add_to_git_credential=False)
    HfApi(token=token).create_repo(
        repo_id=config["output_repo"], repo_type="model", private=False, exist_ok=True
    )

    local_files = dataset_files(config)
    dataset = (
        load_dataset("json", data_files=local_files)
        if local_files
        else load_dataset(config["dataset_repo"], token=token)
    )
    required_splits = {"train", "validation", "test"}
    if not required_splits.issubset(dataset):
        raise ValueError(f"Dataset is missing splits: {required_splits - set(dataset)}")
    prepared = dataset.map(
        _to_prompt_completion,
        fn_kwargs={
            "require_neutral_observations": bool(
                config.get("require_neutral_observations", False)
            )
        },
        remove_columns=dataset["train"].column_names,
        desc="Converting trajectories to prompt/completion pairs",
    )
    eval_dataset = prepared["validation"]
    if config.get("max_eval_examples"):
        # A fixed sample keeps frequent evaluation cheap on short sessions.
        count = min(int(config["max_eval_examples"]), len(eval_dataset))
        eval_dataset = eval_dataset.shuffle(seed=int(config["seed"])).select(range(count))

    # Use float16 consistently across Colab GPU types. Some Colab combinations
    # advertise BF16 support but fail when Accelerate asks PyTorch to unscale
    # BF16 gradients, so capability-based selection is not reliable here.
    compute_dtype = torch.float16
    quantization = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_use_double_quant=True,
        bnb_4bit_compute_dtype=compute_dtype,
    )

    tokenizer = AutoTokenizer.from_pretrained(config["base_model"], token=token)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"

    model = AutoModelForCausalLM.from_pretrained(
        config["base_model"],
        token=token,
        quantization_config=quantization,
        device_map="auto",
        dtype=compute_dtype,
    )
    model.config.use_cache = False
    model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=True)

    peft_config = LoraConfig(
        r=int(config["lora_rank"]),
        lora_alpha=int(config["lora_alpha"]),
        lora_dropout=float(config["lora_dropout"]),
        bias="none",
        task_type="CAUSAL_LM",
        target_modules=[
            "q_proj",
            "k_proj",
            "v_proj",
            "o_proj",
            "gate_proj",
            "up_proj",
            "down_proj",
        ],
    )

    training_args = SFTConfig(
        output_dir=config["output_dir"],
        max_length=int(config["max_length"]),
        completion_only_loss=True,
        num_train_epochs=float(config["num_train_epochs"]),
        learning_rate=float(config["learning_rate"]),
        per_device_train_batch_size=int(config["per_device_train_batch_size"]),
        per_device_eval_batch_size=int(config["per_device_eval_batch_size"]),
        gradient_accumulation_steps=int(config["gradient_accumulation_steps"]),
        gradient_checkpointing=True,
        gradient_checkpointing_kwargs={"use_reentrant": False},
        optim="paged_adamw_8bit",
        lr_scheduler_type="cosine",
        warmup_ratio=float(config["warmup_ratio"]),
        logging_steps=int(config["logging_steps"]),
        eval_strategy="steps",
        eval_steps=int(config["eval_steps"]),
        save_strategy="steps",
        save_steps=int(config["save_steps"]),
        save_total_limit=2,
        load_best_model_at_end=True,
        metric_for_best_model="eval_loss",
        greater_is_better=False,
        fp16=True,
        bf16=False,
        report_to="tensorboard",
        seed=int(config["seed"]),
        dataset_num_proc=2,
        packing=False,
        hub_model_id=config["output_repo"],
        # "checkpoint" also uploads optimizer state, which resuming needs.
        hub_strategy=config.get("hub_strategy", "every_save"),
        hub_always_push=bool(config.get("hub_always_push", False)),
        push_to_hub=True,
    )

    trainer = SFTTrainer(
        model=model,
        args=training_args,
        train_dataset=prepared["train"],
        eval_dataset=eval_dataset,
        processing_class=tokenizer,
        peft_config=peft_config,
    )

    # Qwen's config can cause newly attached LoRA parameters to inherit BF16
    # even though the Colab trainer uses FP16 autocast. FP16 GradScaler cannot
    # unscale BF16 gradients, so keep the small trainable adapter in FP32 while
    # the frozen base model remains quantized to 4-bit.
    trainable_dtypes: dict[str, int] = {}
    for parameter in trainer.model.parameters():
        if parameter.requires_grad:
            if parameter.dtype in {torch.float16, torch.bfloat16}:
                parameter.data = parameter.data.float()
            dtype_name = str(parameter.dtype).replace("torch.", "")
            trainable_dtypes[dtype_name] = trainable_dtypes.get(dtype_name, 0) + parameter.numel()
    if set(trainable_dtypes) != {"float32"}:
        raise RuntimeError(f"Unexpected trainable parameter dtypes: {trainable_dtypes}")
    print(f"Trainable adapter dtypes: {trainable_dtypes}")

    resume_checkpoint = _remote_resume_checkpoint(config, token) if resume_from_hub else None
    print(f"Resuming from {resume_checkpoint}" if resume_checkpoint else "Starting from the base model")
    train_metrics = trainer.train(resume_from_checkpoint=resume_checkpoint).metrics
    trainer.save_model(config["output_dir"])
    tokenizer.save_pretrained(config["output_dir"])
    trainer.log_metrics("train", train_metrics)
    trainer.save_metrics("train", train_metrics)
    trainer.save_state()

    eval_metrics = trainer.evaluate()
    trainer.log_metrics("eval", eval_metrics)
    trainer.save_metrics("eval", eval_metrics)
    trainer.create_model_card(
        model_name="JiraRL Qwen3-0.6B SFT",
        dataset_name=config["dataset_repo"],
        tags=["jira", "agents", "structured-output", "qlora", "sft"],
    )
    trainer.push_to_hub(commit_message="Complete JiraRL QLoRA supervised fine-tuning")

    summary = {
        "base_model": config["base_model"],
        "dataset_repo": config["dataset_repo"],
        "output_repo": config["output_repo"],
        "train_examples": len(prepared["train"]),
        "validation_examples": len(eval_dataset),
        "test_examples_reserved": len(prepared["test"]),
        "require_neutral_observations": bool(
            config.get("require_neutral_observations", False)
        ),
        "train_metrics": train_metrics,
        "eval_metrics": eval_metrics,
    }
    summary_path = Path(config["output_dir"]) / "experiment_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    HfApi(token=token).upload_file(
        path_or_fileobj=summary_path,
        path_in_repo="experiment_summary.json",
        repo_id=config["output_repo"],
        repo_type="model",
        commit_message="Add SFT experiment summary",
    )
    print(json.dumps(summary, indent=2))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--config", type=Path, default=Path("training/sft_config.json")
    )
    parser.add_argument(
        "--resume-from-hub",
        action="store_true",
        help="Continue from the Hub's last-checkpoint after a lost session; starts fresh if none",
    )
    args = parser.parse_args()
    run_training(load_config(args.config), resume_from_hub=args.resume_from_hub)


if __name__ == "__main__":
    main()
