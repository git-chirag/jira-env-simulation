"""Confirm that this machine reproduces the published SFT decisions.

The adapter needs 4-bit base weights. Loaded any other way it still answers in
valid JSON but gets stuck on familiar episodes, so check before trusting scores.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from training.evaluate_sft_rollouts import QuantizedSFTPolicy, load_config

# Four episodes, 50 decisions. The first three fail at full precision.
EPISODES = {("medium", 2002), ("hard", 2000), ("hard", 2001), ("hard", 2002)}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=("cuda", "mps", "cpu"), required=True)
    args = parser.parse_args()

    from huggingface_hub import hf_hub_download

    config = load_config(PROJECT_ROOT / "training/sft_neutral_rollout_config.json")
    published = hf_hub_download(config["adapter_repo"], f"{config['upload_path']}/rollouts.jsonl")
    episodes = [json.loads(line) for line in Path(published).read_text(encoding="utf-8").splitlines()]
    steps = [
        step for episode in episodes
        if (episode["task_id"], episode["seed"]) in EPISODES for step in episode["steps"]
    ]
    policy = QuantizedSFTPolicy({**config, "device": args.device}, None)
    matched = sum(policy.decide(step["observation"], []).action == step["action"] for step in steps)
    print(f"{matched}/{len(steps)} decisions match the published run")
    if matched != len(steps):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
