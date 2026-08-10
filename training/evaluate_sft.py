"""Compare base Qwen and the SFT adapter on untouched Jira examples.

Unlike validation token accuracy, this module asks each model to generate a
complete action without seeing the expert answer. Heavy ML imports remain in
``run_evaluation`` so metric unit tests can run on a normal laptop.
"""

from __future__ import annotations

import argparse
import gc
import json
import os
import re
import sys
from pathlib import Path
from typing import Any, Iterable

# Direct execution (``python training/evaluate_sft.py``) places only the
# training directory on sys.path. Add the repository root so shared policy
# validation is available whether the evaluator is run as a file or module.
PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from policies import ACTION_NAMES, normalize_action


REQUIRED_CONFIG_KEYS = {
    "base_model",
    "adapter_repo",
    "dataset_repo",
    "upload_repo",
    "output_dir",
    "split",
    "max_examples",
    "max_input_length",
    "max_new_tokens",
    "batch_size",
    "seed",
}
METRIC_KEYS = (
    "strict_json",
    "schema_valid",
    "semantic_action_correct",
    "semantic_ticket_correct",
    "semantic_core_correct",
    "normalized_action_match",
)


def load_config(path: Path) -> dict[str, Any]:
    """Load and validate the checked-in, reproducible evaluation settings."""

    config = json.loads(path.read_text(encoding="utf-8"))
    missing = REQUIRED_CONFIG_KEYS - set(config)
    if missing:
        raise ValueError(f"Evaluation config is missing: {', '.join(sorted(missing))}")
    if config["split"] != "test":
        raise ValueError("Final SFT generation metrics must use the untouched test split")
    for key in ("max_examples", "max_input_length", "max_new_tokens", "batch_size"):
        if int(config[key]) < 1:
            raise ValueError(f"{key} must be positive")
    return config


def reference_action(example: dict[str, Any]) -> dict[str, Any]:
    """Read the expert action that is used only after model generation."""

    messages = example["messages"]
    if [message["role"] for message in messages] != ["system", "user", "assistant"]:
        raise ValueError("Expected system, user, assistant message order")
    expected = normalize_action(messages[2]["content"])
    if expected is None:
        raise ValueError("Test row contains an invalid expert action")
    return expected


def is_strict_json_object(text: str) -> bool:
    """Return true only for a bare JSON object, with no prose or code fence."""

    try:
        return isinstance(json.loads((text or "").strip()), dict)
    except (json.JSONDecodeError, TypeError):
        return False


def diagnostic_action(text: str) -> dict[str, Any] | None:
    """Extract core intent leniently without claiming API schema validity."""

    candidate = (text or "").strip()
    if candidate.startswith("```"):
        candidate = re.sub(
            r"^```(?:json)?\s*|\s*```$", "", candidate, flags=re.IGNORECASE
        )
    try:
        payload = json.loads(candidate)
    except (json.JSONDecodeError, TypeError):
        return None
    if not isinstance(payload, dict):
        return None
    action = str(payload.get("action", "")).strip().lower()
    if action not in ACTION_NAMES:
        return None
    ticket_id = payload.get("ticket_id")
    if isinstance(ticket_id, str) and ticket_id.strip().isdigit():
        ticket_id = int(ticket_id.strip())
    if not isinstance(ticket_id, int) or isinstance(ticket_id, bool):
        return {"action": action, "ticket_id": None}
    return {"action": action, "ticket_id": ticket_id}


def score_prediction(raw_prediction: str, expected: dict[str, Any]) -> dict[str, Any]:
    """Score one free generation against its hidden expert action."""

    predicted = normalize_action(raw_prediction)
    diagnostic = diagnostic_action(raw_prediction)
    action_correct = bool(diagnostic and diagnostic["action"] == expected["action"])
    ticket_correct = bool(diagnostic and diagnostic["ticket_id"] == expected["ticket_id"])
    return {
        "strict_json": is_strict_json_object(raw_prediction),
        "schema_valid": predicted is not None,
        "semantic_action_correct": action_correct,
        "semantic_ticket_correct": ticket_correct,
        "semantic_core_correct": action_correct and ticket_correct,
        "normalized_action_match": bool(predicted == expected),
        "prediction": predicted,
        "diagnostic_action": diagnostic,
    }


def aggregate_records(records: Iterable[dict[str, Any]]) -> dict[str, Any]:
    """Aggregate per-example booleans into overall and per-task rates."""

    materialized = list(records)
    if not materialized:
        raise ValueError("Cannot aggregate an empty evaluation")

    def rates(rows: list[dict[str, Any]]) -> dict[str, float | int]:
        return {
            "examples": len(rows),
            **{
                f"{key}_rate": round(sum(bool(row[key]) for row in rows) / len(rows), 6)
                for key in METRIC_KEYS
            },
        }

    task_names = sorted({str(record["task_id"]) for record in materialized})
    return {
        **rates(materialized),
        "by_task": {
            task_name: rates(
                [record for record in materialized if str(record["task_id"]) == task_name]
            )
            for task_name in task_names
        },
    }


def _batched(rows: list[dict[str, Any]], size: int) -> Iterable[list[dict[str, Any]]]:
    for start in range(0, len(rows), size):
        yield rows[start : start + size]


def _load_quantized_model(config: dict[str, Any], adapter: bool, token: str):
    """Load one 4-bit model at a time so evaluation fits a free Colab GPU."""

    import torch
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, BitsAndBytesConfig

    quantization = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_use_double_quant=True,
        bnb_4bit_compute_dtype=torch.float16,
    )
    model = AutoModelForCausalLM.from_pretrained(
        config["base_model"],
        token=token,
        quantization_config=quantization,
        device_map="auto",
        dtype=torch.float16,
    )
    if adapter:
        model = PeftModel.from_pretrained(model, config["adapter_repo"], token=token)
    model.eval()
    return model


def generate_predictions(
    label: str,
    rows: list[dict[str, Any]],
    tokenizer,
    config: dict[str, Any],
    token: str,
    adapter: bool,
) -> list[dict[str, Any]]:
    """Generate deterministic actions and retain auditable per-row scores."""

    import torch
    from tqdm.auto import tqdm

    model = _load_quantized_model(config, adapter=adapter, token=token)
    records: list[dict[str, Any]] = []
    try:
        batches = list(_batched(rows, int(config["batch_size"])))
        for batch in tqdm(batches, desc=f"Generating {label}"):
            # The assistant answer is deliberately excluded. Disabling Qwen's
            # thinking mode keeps the requested output limited to one JSON action.
            prompts = [
                tokenizer.apply_chat_template(
                    row["messages"][:2],
                    tokenize=False,
                    add_generation_prompt=True,
                    enable_thinking=False,
                )
                for row in batch
            ]
            encoded = tokenizer(
                prompts,
                return_tensors="pt",
                padding=True,
                truncation=True,
                max_length=int(config["max_input_length"]),
            ).to(model.device)
            with torch.inference_mode():
                outputs = model.generate(
                    **encoded,
                    do_sample=False,
                    max_new_tokens=int(config["max_new_tokens"]),
                    pad_token_id=tokenizer.pad_token_id,
                    eos_token_id=tokenizer.eos_token_id,
                )
            generated = outputs[:, encoded["input_ids"].shape[1] :]
            texts = tokenizer.batch_decode(generated, skip_special_tokens=True)

            for row, raw_prediction in zip(batch, texts, strict=True):
                expected = reference_action(row)
                score = score_prediction(raw_prediction, expected)
                records.append(
                    {
                        "task_id": row["task_id"],
                        "seed": row["seed"],
                        "step": row["step"],
                        "expected": expected,
                        "raw_prediction": raw_prediction.strip(),
                        **score,
                    }
                )
    finally:
        del model
        gc.collect()
        torch.cuda.empty_cache()
    return records


def _write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    with path.open("w", encoding="utf-8") as output:
        for row in rows:
            output.write(json.dumps(row, ensure_ascii=False) + "\n")


def run_evaluation(config: dict[str, Any]) -> dict[str, Any]:
    """Run both models, save auditable results, and upload them with the adapter."""

    import torch
    from datasets import load_dataset
    from huggingface_hub import HfApi, login
    from transformers import AutoTokenizer, set_seed

    token = os.getenv("HF_TOKEN")
    if not token:
        raise RuntimeError("HF_TOKEN is missing. Add it through Colab Secrets.")
    if not torch.cuda.is_available():
        raise RuntimeError("A CUDA GPU is required. Select a GPU Colab runtime.")

    login(token=token, add_to_git_credential=False)
    set_seed(int(config["seed"]))
    dataset = load_dataset(config["dataset_repo"], split=config["split"], token=token)
    row_count = min(int(config["max_examples"]), len(dataset))
    rows = [dataset[index] for index in range(row_count)]

    tokenizer = AutoTokenizer.from_pretrained(config["base_model"], token=token)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "left"

    outputs: dict[str, list[dict[str, Any]]] = {}
    outputs["base"] = generate_predictions(
        "base", rows, tokenizer, config, token, adapter=False
    )
    outputs["sft"] = generate_predictions(
        "sft", rows, tokenizer, config, token, adapter=True
    )
    metrics = {label: aggregate_records(records) for label, records in outputs.items()}
    improvement = {
        f"{key}_rate": round(
            float(metrics["sft"][f"{key}_rate"]) - float(metrics["base"][f"{key}_rate"]),
            6,
        )
        for key in METRIC_KEYS
    }
    summary = {
        "base_model": config["base_model"],
        "adapter_repo": config["adapter_repo"],
        "dataset_repo": config["dataset_repo"],
        "split": config["split"],
        "examples": row_count,
        "generation": {
            "max_input_length": int(config["max_input_length"]),
            "max_new_tokens": int(config["max_new_tokens"]),
            "deterministic": True,
            "thinking_enabled": False,
        },
        "metrics": metrics,
        "sft_minus_base": improvement,
    }

    output_dir = Path(config["output_dir"])
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    for label, records in outputs.items():
        _write_jsonl(output_dir / f"{label}_predictions.jsonl", records)

    HfApi(token=token).upload_folder(
        folder_path=output_dir,
        path_in_repo="evaluation/sft-held-out",
        repo_id=config["upload_repo"],
        repo_type="model",
        commit_message="Add held-out base versus SFT evaluation",
    )
    print(json.dumps(summary, indent=2))
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--config", type=Path, default=Path("training/sft_eval_config.json")
    )
    args = parser.parse_args()
    run_evaluation(load_config(args.config))


if __name__ == "__main__":
    main()
