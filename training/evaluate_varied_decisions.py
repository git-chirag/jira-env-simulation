"""Score one-step decisions on the varied validation rows.

    python -m training.evaluate_varied_decisions --adapter <repo or folder> --device cuda

Use this to compare adapters while developing, so the reserved test suite stays
untouched until the end. It measures single decisions, not whole episodes.
"""

from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from server.jira_environment import JiraTaskEnvironment
from tasks.varied_scenarios import HELD_OUT_STYLE
from training.ood_overlap import state_signature
from training.varied_journeys import _next_move, environment_before


def is_right(env: JiraTaskEnvironment, action: dict[str, Any] | None) -> bool:
    """Accept the correct move on any equally urgent available ticket.

    The expert breaks ties by lowest ID. Another ticket of the same priority is
    just as good, so it is not counted as a mistake.
    """

    ticket = env._get_ticket(action["ticket_id"]) if action else None
    if ticket is None or ticket.status == "resolved" or env._is_blocked(ticket):
        return False
    return (
        ticket.priority == env._select_focus_ticket().priority
        and action["action"] == _next_move(ticket)
    )


def summarize(records: list[dict[str, Any]]) -> dict[str, Any]:
    def rate(rows: list[dict[str, Any]]) -> str:
        return f"{sum(row['right'] for row in rows)}/{len(rows)}"

    groups: dict[str, list[dict[str, Any]]] = {"all": records}
    for row in records:
        wording = "canonical" if row["style"] == "canonical" else (
            "validation-only wording" if row["style"] == HELD_OUT_STYLE else "other wording"
        )
        groups.setdefault(f"wording: {wording}", []).append(row)
        groups.setdefault("after a mistake" if row["after_mistake"] else "no mistake before", []).append(row)
        groups.setdefault("queue of 8 or more" if row["queue_size"] >= 8 else "queue of 7 or fewer", []).append(row)
    return {name: rate(rows) for name, rows in sorted(groups.items())}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data-dir", type=Path, default=Path("data/varied-v3"))
    parser.add_argument("--adapter", required=True, help="Hub repository or local folder")
    parser.add_argument("--device", choices=("cuda", "mps", "cpu"), default="cuda")
    parser.add_argument("--limit", type=int, help="Score a fixed random sample of this many rows")
    parser.add_argument("--output", type=Path, default=Path("outputs/varied-decisions.json"))
    args = parser.parse_args()

    from training.evaluate_sft_rollouts import QuantizedSFTPolicy

    with (args.data_dir / "validation.jsonl").open(encoding="utf-8") as source:
        rows = [row for line in source if (row := json.loads(line))["source"] == "varied"]
    if args.limit:
        rows = random.Random(0).sample(rows, min(args.limit, len(rows)))
    policy = QuantizedSFTPolicy(
        {
            "base_model": "Qwen/Qwen3-0.6B", "adapter_repo": args.adapter, "policy_name": "candidate",
            "max_input_length": 2048, "max_new_tokens": 64, "device": args.device,
        },
        None,
    )
    records = []
    for index, row in enumerate(rows, start=1):
        env = environment_before(row["seed"], row["step"])
        decision = policy.decide(row["messages"][1]["content"], [])
        records.append({
            "seed": row["seed"], "step": row["step"], "style": row["style"],
            "after_mistake": row["after_mistake"], "queue_size": len(env._tickets),
            "state": state_signature(env), "expert": json.loads(row["messages"][2]["content"]),
            "answer": decision.raw_response, "right": is_right(env, decision.action),
        })
        if index % 20 == 0:
            print(f"{index}/{len(rows)}: {sum(item['right'] for item in records)} right", flush=True)
    report = {"adapter": args.adapter, "rows": len(records), "right": summarize(records), "records": records}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report["right"], indent=2))


if __name__ == "__main__":
    main()
