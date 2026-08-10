"""Rescore saved base/SFT generations without loading either language model."""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
from typing import Any


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from training.evaluate_sft import METRIC_KEYS, aggregate_records, load_config, score_prediction


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line]


def _write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    with path.open("w", encoding="utf-8") as output:
        for row in rows:
            output.write(json.dumps(row, ensure_ascii=False) + "\n")


def run_rescore(config: dict[str, Any]) -> dict[str, Any]:
    """Download raw predictions, apply independent metrics, and replace results."""

    from huggingface_hub import HfApi, hf_hub_download, login

    token = os.getenv("HF_TOKEN")
    if not token:
        raise RuntimeError("HF_TOKEN is missing. Add it through Colab Secrets.")
    login(token=token, add_to_git_credential=False)
    output_dir = Path(config["output_dir"])
    output_dir.mkdir(parents=True, exist_ok=True)
    rescored: dict[str, list[dict[str, Any]]] = {}

    for label in ("base", "sft"):
        downloaded = Path(
            hf_hub_download(
                repo_id=config["adapter_repo"],
                filename=f"evaluation/sft-held-out/{label}_predictions.jsonl",
                token=token,
            )
        )
        rows = _read_jsonl(downloaded)
        rescored[label] = []
        for row in rows:
            score = score_prediction(row["raw_prediction"], row["expected"])
            rescored[label].append(
                {
                    "task_id": row["task_id"],
                    "seed": row["seed"],
                    "step": row["step"],
                    "expected": row["expected"],
                    "raw_prediction": row["raw_prediction"],
                    **score,
                }
            )
        _write_jsonl(output_dir / f"{label}_predictions.jsonl", rescored[label])

    metrics = {label: aggregate_records(rows) for label, rows in rescored.items()}
    summary = {
        "base_model": config["base_model"],
        "adapter_repo": config["adapter_repo"],
        "dataset_repo": config["dataset_repo"],
        "split": config["split"],
        "examples": len(rescored["base"]),
        "rescored_without_generation": True,
        "metric_note": (
            "Schema validity remains strict; semantic action/ticket metrics safely "
            "coerce digit-only ticket-id strings for diagnosis."
        ),
        "metrics": metrics,
        "sft_minus_base": {
            f"{key}_rate": round(
                float(metrics["sft"][f"{key}_rate"])
                - float(metrics["base"][f"{key}_rate"]),
                6,
            )
            for key in METRIC_KEYS
        },
    }
    (output_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    HfApi(token=token).upload_folder(
        folder_path=output_dir,
        path_in_repo="evaluation/sft-held-out",
        repo_id=config["upload_repo"],
        repo_type="model",
        commit_message="Correct held-out semantic scoring",
    )
    print(json.dumps(summary, indent=2))
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--config", type=Path, default=Path("training/sft_eval_config.json")
    )
    args = parser.parse_args()
    run_rescore(load_config(args.config))


if __name__ == "__main__":
    main()
