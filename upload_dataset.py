"""Safely upload only validated Jira trajectory artifacts to Hugging Face."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from huggingface_hub import HfApi

from validate_training_data import validate_dataset


DEFAULT_REPO_ID = "chirag070901/jira-agent-trajectories"
DATA_FILES = ("train.jsonl", "validation.jsonl", "test.jsonl", "manifest.json", "statistics.json")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo-id", default=DEFAULT_REPO_ID)
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--dataset-card", type=Path, default=Path("dataset_card.md"))
    parser.add_argument("--private", action="store_true")
    args = parser.parse_args()

    # Revalidate immediately before upload so stale or manually edited files
    # cannot bypass the checks performed during generation.
    statistics = validate_dataset(args.data_dir)
    (args.data_dir / "statistics.json").write_text(
        json.dumps(statistics, indent=2), encoding="utf-8"
    )
    if not args.dataset_card.is_file():
        raise FileNotFoundError(f"Missing dataset card: {args.dataset_card}")

    api = HfApi()
    api.create_repo(
        repo_id=args.repo_id,
        repo_type="dataset",
        private=args.private,
        exist_ok=True,
    )
    for filename in DATA_FILES:
        path = args.data_dir / filename
        if not path.is_file():
            raise FileNotFoundError(f"Missing upload artifact: {path}")
        api.upload_file(
            path_or_fileobj=path,
            path_in_repo=filename,
            repo_id=args.repo_id,
            repo_type="dataset",
            commit_message=f"Upload validated {filename}",
        )
    api.upload_file(
        path_or_fileobj=args.dataset_card,
        path_in_repo="README.md",
        repo_id=args.repo_id,
        repo_type="dataset",
        commit_message="Document Jira agent trajectory dataset",
    )
    print(f"Uploaded validated dataset to https://huggingface.co/datasets/{args.repo_id}")


if __name__ == "__main__":
    main()
