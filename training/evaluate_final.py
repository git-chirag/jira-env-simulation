"""Compare the RL model with SFT-v3 once, on journeys nothing has used before.

    python -m training.evaluate_final --candidate path/to/best

Three sets, both models on identical episodes:

- ``new_varied`` decides the result: 1,000 varied journeys. Neither model's
  training, checkpoint choice, or earlier reports used these seeds. Some use a
  text format and a kind of dependency graph that training never shows.
- ``new_harder``: 40 unused episodes from each family of the harder suite.
- ``original``: the 60 test episodes behind the published results, unchanged.

Run it once, after training has finished. Choosing between models with it would
turn it into another validation set. Finished parts are saved, so the same
command continues after a disconnect.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Callable, Iterator


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from tasks.ood_scenarios import OOD_FAMILIES, build_ood_scenario
from tasks.varied_scenarios import build_varied_scenario
from training.evaluate_grpo import compare_episodes, run_episodes, standard_starts
from training.evaluate_ood_rollouts import scoring_hash
from training.failure_states import Sampler, load_policy
from training.grpo import journey_environment
from training.ood_environment import OODJiraEnvironment
from training.rl import standard_got_worse


# Validation seeds below 32,000 chose the SFT-v3 and RL checkpoints. Episodes
# 100,000 to 100,039 of the harder suite already have published SFT-v3 scores.
NEW_VARIED_SEEDS = range(32_000, 33_000)
NEW_HARDER_SEEDS = range(100_040, 100_080)
PART_SIZE = 100


def final_parts() -> Iterator[tuple[str, str, list[tuple[str, int]], Callable]]:
    """Yield ``(set, part name, episodes, environment maker)``."""

    for first in range(NEW_VARIED_SEEDS.start, NEW_VARIED_SEEDS.stop, PART_SIZE):
        seeds = range(first, min(first + PART_SIZE, NEW_VARIED_SEEDS.stop))
        starts = [(build_varied_scenario(seed)["task_id"], seed) for seed in seeds]
        yield "new_varied", f"new_varied_{first}", starts, journey_environment
    for family in OOD_FAMILIES:
        starts = [
            (build_ood_scenario(family, seed)["task_id"], seed) for seed in NEW_HARDER_SEEDS
        ]
        yield (
            "new_harder", f"new_harder_{family}", starts,
            lambda seed, family=family: OODJiraEnvironment(family),
        )
    yield "original", "original", standard_starts("test", 20), journey_environment


def play(name: str, adapter: str, folder: Path, load: Callable[[], Sampler]) -> dict[str, list]:
    """Run or reload every part for one model."""

    folder.mkdir(parents=True, exist_ok=True)
    key = {"adapter": adapter, "scoring_code": scoring_hash()}
    results: dict[str, list[dict[str, Any]]] = {}
    sampler = None
    for group, part, starts, make_env in final_parts():
        path = folder / f"{name}_{part}.json"
        if path.exists():
            saved = json.loads(path.read_text(encoding="utf-8"))
            if saved["key"] != key:
                raise SystemExit(f"{path} came from another model or code; use another --output-dir")
            rows = saved["episodes"]
        else:
            sampler = sampler or load()
            rows = run_episodes(starts, sampler, make_env)
            partial = path.with_suffix(".partial")
            partial.write_text(json.dumps({"key": key, "episodes": rows}), encoding="utf-8")
            partial.replace(path)
        completed = sum(row["completed"] for row in rows)
        print(f"{name} {part}: {completed}/{len(rows)} completed", flush=True)
        # Suite families reuse seeds, so name the part to keep episodes distinct.
        results.setdefault(group, []).extend({**row, "part": part} for row in rows)
    return results


def judge(sft: dict[str, list], candidate: dict[str, list]) -> dict[str, Any]:
    """RL wins if it completes more new varied journeys, beyond chance.

    The original episodes must stay intact by the rule that chose the checkpoint.
    """

    sets = {group: compare_episodes(sft[group], candidate[group]) for group in sft}
    families = sorted({row["part"] for row in sft["new_harder"]})
    checks = {
        "new_varied_completion_improved": sets["new_varied"]["completed"]["difference_95"][0] > 0.0,
        "original_not_worse": not standard_got_worse(sft["original"], candidate["original"]),
    }
    return {
        "rl_improved": all(checks.values()),
        "checks": checks,
        "sets": sets,
        "new_harder_completed": {
            part.removeprefix("new_harder_"): {
                name: sum(row["completed"] for row in rows["new_harder"] if row["part"] == part)
                for name, rows in (("sft", sft), ("candidate", candidate))
            }
            for part in families
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", type=Path, default=PROJECT_ROOT / "training/rl_config.json")
    parser.add_argument("--candidate", help="Adapter path or repo; default is output_dir/best")
    parser.add_argument("--output-dir", type=Path, help="Default is output_dir/final")
    args = parser.parse_args()
    config = json.loads(args.config.read_text(encoding="utf-8"))
    folder = args.output_dir or Path(config["output_dir"]) / "final"
    adapters = {
        "sft": config["sft_adapter_repo"],
        "candidate": args.candidate or str(Path(config["output_dir"]) / "best"),
    }
    if not args.candidate and not Path(adapters["candidate"]).exists():
        raise SystemExit("Training kept no checkpoint that beat SFT-v3 on validation")
    results = {
        name: play(name, adapter, folder, lambda: load_policy(config, adapter, expand=True))
        for name, adapter in adapters.items()
    }
    verdict = judge(results["sft"], results["candidate"])
    (folder / "result.json").write_text(json.dumps(verdict, indent=2), encoding="utf-8")
    print(json.dumps(verdict, indent=2))
    if not verdict["rl_improved"]:
        raise SystemExit(2)


if __name__ == "__main__":
    main()
