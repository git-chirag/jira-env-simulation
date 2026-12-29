"""Train the SFT policy with reinforcement learning on the states it reaches.

Each update looks at a batch of live journeys, all played by the current policy:

1. In each state the policy samples several actions. Together they form a group.
2. The environment scores every action.
3. Actions that beat their group's average become more likely and the others less
   likely. A group whose actions all scored the same teaches nothing.
4. Each journey moves on with the most common of its sampled actions, which is
   close to what the policy would do when it is not sampling.

This is the GRPO update with one gradient step per batch. ``training.grpo`` drew
states once, from the starting policy. Here they follow the policy as it changes,
so it keeps practising on the consequences of its own actions, including being
stuck. That is what supervised training on expert decisions does not cover.

The reward covers one action rather than the whole journey. In this environment
an action's score already says whether it moved the queue forward in the right
order, so a whole-journey reward would add noise and no new information.

Every ``validate_every`` updates the policy plays fixed validation journeys. The
best checkpoint that keeps the standard episodes intact is saved as ``best``.
"""

from __future__ import annotations

import argparse
import json
import random
import shutil
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Any, Iterator, Sequence


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from experiment_splits import seeds_for_split
from models import JiraTaskAction
from policies import normalize_action
from tasks.definitions import TASK_NAMES
from tasks.varied_scenarios import build_varied_scenario, varied_seeds
from training.evaluate_grpo import run_episodes, validation_starts
from training.failure_states import FIRST_TRAIN_SEED, TextSampler, load_policy, make_prompt
from training.grpo import (
    expert_action_for_environment,
    journey_environment,
    score_priority_progress,
)
from training.ood_overlap import state_signature
from training.varied_journeys import reserved_suite_states


def load_config(path: Path) -> dict[str, Any]:
    config = json.loads(path.read_text(encoding="utf-8"))
    if int(config["samples_per_state"]) < 2:
        raise ValueError("samples_per_state must be at least 2 to compare actions")
    if int(config["live_journeys"]) < int(config["states_per_update"]):
        raise ValueError("live_journeys must be at least states_per_update")
    if not 0.0 <= float(config["standard_share"]) < 1.0:
        raise ValueError("standard_share must be in [0, 1)")
    return config


def training_episodes(standard_share: float, seed: int) -> Iterator[tuple[str, int]]:
    """Yield ``(task_id, seed)`` forever, from training seeds only."""

    rng = random.Random(seed)
    varied = [value for value in varied_seeds("train") if value >= FIRST_TRAIN_SEED]
    standard = seeds_for_split("train")
    while True:
        if rng.random() < standard_share:
            yield rng.choice(TASK_NAMES), rng.choice(standard)
        else:
            value = rng.choice(varied)
            yield build_varied_scenario(value)["task_id"], value


class LiveJourney:
    """One journey the policy is part-way through."""

    def __init__(self, task_id: str, seed: int, max_mistakes_in_a_row: int) -> None:
        self.task_id, self.seed = task_id, seed
        self._limit = max_mistakes_in_a_row
        self._mistakes = 0
        self._prefix: list[dict[str, Any]] = []
        self.env = journey_environment(seed)
        self.text = self.env.reset(task_id=task_id, seed=seed, observation_mode="neutral").text

    @property
    def done(self) -> bool:
        return self.env.state.done

    def score(self, answer: str) -> float:
        """Score an answer on a copy of the current state."""

        env = journey_environment(self.seed)
        env.reset(task_id=self.task_id, seed=self.seed, observation_mode="neutral")
        for action in self._prefix:
            env.step(JiraTaskAction(**action))
        return score_priority_progress(env, normalize_action(answer))

    def advance(self, answer: str, reward: float) -> None:
        """Play the answer; after a long run of mistakes the expert moves instead."""

        self._mistakes = 0 if reward == 1.0 else self._mistakes + 1
        action = normalize_action(answer)
        if action is None or self._mistakes > self._limit:
            action = expert_action_for_environment(self.env)
            self._mistakes = 0
        self.text = self.env.step(JiraTaskAction(**action)).text
        self._prefix.append(action)


class JourneyPool:
    """Keep a fixed number of live journeys, replacing each one that ends."""

    def __init__(self, config: dict[str, Any], seed: int, reserved: set[str]) -> None:
        self._episodes = training_episodes(float(config["standard_share"]), seed)
        self._limit = int(config["max_mistakes_in_a_row"])
        self._reserved = reserved
        self._rng = random.Random(seed)
        self._live = [self._new() for _ in range(int(config["live_journeys"]))]
        # Start at different points, so a batch is not all opening moves.
        for journey in self._live:
            for _ in range(self._rng.randrange(8)):
                expert = json.dumps(expert_action_for_environment(journey.env))
                journey.advance(expert, 1.0)
                if journey.done:
                    break
        self._live = [self._skip_reserved(journey) for journey in self._live]

    def _new(self) -> LiveJourney:
        return LiveJourney(*next(self._episodes), self._limit)

    def _skip_reserved(self, journey: LiveJourney) -> LiveJourney:
        """Pass over finished journeys and states from the harder test suite.

        The original scenarios share some states with that suite, as they did in
        SFT, and SFT already trained on them, so those are not skipped.
        """

        while journey.done or (
            journey.seed >= FIRST_TRAIN_SEED and state_signature(journey.env) in self._reserved
        ):
            if journey.done:
                journey = self._new()
            else:
                journey.advance(json.dumps(expert_action_for_environment(journey.env)), 1.0)
        return journey

    def draw(self, count: int) -> list[int]:
        return self._rng.sample(range(len(self._live)), count)

    def __getitem__(self, index: int) -> LiveJourney:
        return self._live[index]

    def advance(self, index: int, answer: str, reward: float) -> None:
        self._live[index].advance(answer, reward)
        self._live[index] = self._skip_reserved(self._live[index])


def answer_weights(
    answers: Sequence[Sequence[int]], rewards: Sequence[float]
) -> dict[tuple[int, ...], float]:
    """Give each distinct answer its total advantage over the group average."""

    average = sum(rewards) / len(rewards)
    weights: dict[tuple[int, ...], float] = {}
    for tokens, reward in zip(answers, rewards, strict=True):
        key = tuple(tokens)
        weights[key] = weights.get(key, 0.0) + (reward - average) / len(rewards)
    return weights


def answer_log_probabilities(
    model, prompt: Sequence[int], answers: Sequence[Sequence[int]], temperature: float
):
    """Log-probability of each whole answer under the sampling temperature.

    The prompt is far longer than the answers, so it runs once and the answers
    share it. Repeating it for each answer would not fit in a T4's memory.
    """

    import torch

    device = model.device
    longest = max(len(answer) for answer in answers)
    ids = torch.zeros((len(answers), longest), dtype=torch.long, device=device)
    mask = torch.zeros_like(ids)
    for row, answer in enumerate(answers):
        ids[row, : len(answer)] = torch.tensor(answer, device=device)
        mask[row, : len(answer)] = 1
    # The logits at each position predict the next token.
    shared = model(
        input_ids=torch.tensor([list(prompt)], device=device), use_cache=True, logits_to_keep=1
    )
    logits = shared.logits.expand(len(answers), -1, -1)
    if longest > 1:
        cache = shared.past_key_values
        cache.batch_repeat_interleave(len(answers))
        seen = torch.ones((len(answers), len(prompt)), dtype=torch.long, device=device)
        rest = model(
            input_ids=ids[:, :-1],
            attention_mask=torch.cat([seen, mask[:, :-1]], dim=1),
            past_key_values=cache,
            use_cache=True,
        )
        logits = torch.cat([logits, rest.logits], dim=1)
    logs = (logits.float() / temperature).log_softmax(-1)
    chosen = logs.gather(-1, ids[..., None]).squeeze(-1)
    return (chosen * mask).sum(-1)


# T4 GPUs compute in half precision, where small gradients would round to zero.
LOSS_SCALE = 1024.0


class Learner:
    """Turn scored groups into one optimizer step."""

    def __init__(self, model, config: dict[str, Any]) -> None:
        import torch

        self.model = model
        self.parameters = [p for p in model.parameters() if p.requires_grad]
        for parameter in self.parameters:
            parameter.data = parameter.data.float()
        self.optimizer = torch.optim.AdamW(
            self.parameters, lr=float(config["learning_rate"]), weight_decay=0.0
        )
        self._rate = float(config["learning_rate"])
        self._warmup = int(config["warmup_updates"])
        self._clip = float(config["max_grad_norm"])
        self._temperature = float(config["temperature"])

    def step(self, update: int, groups: Sequence[tuple[Sequence[int], dict]]) -> float | None:
        """Apply one update from ``(prompt, answer weights)``; return the gradient size."""

        import torch

        for prompt, weights in groups:
            answers = list(weights)
            logs = answer_log_probabilities(self.model, prompt, answers, self._temperature)
            advantage = torch.tensor([weights[answer] for answer in answers], device=logs.device)
            loss = -(advantage * logs).sum() / len(groups)
            (loss * LOSS_SCALE).backward()
        for parameter in self.parameters:
            if parameter.grad is not None:
                parameter.grad /= LOSS_SCALE
        size = float(torch.nn.utils.clip_grad_norm_(self.parameters, self._clip))
        usable = size == size and size != float("inf")
        if usable:
            for group in self.optimizer.param_groups:
                group["lr"] = self._rate * min(1.0, update / max(1, self._warmup))
            self.optimizer.step()
        self.optimizer.zero_grad(set_to_none=True)
        return size if usable else None


def train_once(
    update: int, pool: JourneyPool, sampler: TextSampler, learner: Learner, config: dict[str, Any]
) -> dict[str, Any]:
    """Sample, score, learn, and move the journeys on."""

    import torch

    torch.manual_seed(int(config["seed"]) * 100_003 + update)
    started = time.monotonic()
    count = int(config["samples_per_state"])
    chosen = pool.draw(int(config["states_per_update"]))
    sampled = sampler.generate_ids(
        [make_prompt(pool[index].text) for index in chosen], count, **sampler.sampling_options()
    )
    groups, all_rewards = [], []
    moves = []
    for index, (prompt, answers) in zip(chosen, sampled, strict=True):
        texts = [sampler.decode(tokens) for tokens in answers]
        scores = {text: pool[index].score(text) for text in set(texts)}
        rewards = [scores[text] for text in texts]
        all_rewards.append(rewards)
        usual = Counter(texts).most_common(1)[0][0]
        moves.append((index, usual, scores[usual]))
        if max(rewards) != min(rewards) and len(prompt) <= int(config["max_prompt_length"]):
            groups.append((prompt, answer_weights(answers, rewards)))
    sampling_time = time.monotonic() - started
    size = learner.step(update, groups) if groups else None
    for move in moves:
        pool.advance(*move)
    return {
        "update": update,
        "mean_reward": round(sum(map(sum, all_rewards)) / (len(chosen) * count), 4),
        "groups": len(chosen),
        "groups_used": len(groups),
        "groups_all_wrong": sum(max(rewards) < 1.0 for rewards in all_rewards),
        "gradient_norm": None if size is None else round(size, 4),
        "sampling_seconds": round(sampling_time, 1),
        "seconds": round(time.monotonic() - started, 1),
    }


def summarize_validation(episodes: dict[str, list[dict[str, Any]]]) -> dict[str, dict[str, float]]:
    return {
        group: {
            metric: round(sum(float(row[metric]) for row in rows) / len(rows), 6)
            for metric in ("completed", "return", "action_score", "stuck")
        }
        for group, rows in episodes.items()
    }


def is_better(candidate: dict[str, Any], best: dict[str, Any], start: dict[str, Any]) -> bool:
    """More varied journeys completed, with the standard episodes no worse than SFT.

    Ties go to the higher return. The standard return may dip by 0.01, less than
    the 0.04 lost by the first GRPO run, because it is exact to rounding only.
    """

    keeps_standard = (
        candidate["standard"]["completed"] >= start["standard"]["completed"]
        and candidate["standard"]["return"] >= start["standard"]["return"] - 0.01
    )
    key = lambda scores: (scores["varied"]["completed"], scores["varied"]["return"])  # noqa: E731
    return keeps_standard and key(candidate) > key(best)


def _write_json(path: Path, value: Any) -> None:
    partial = path.with_suffix(".partial")
    partial.write_text(json.dumps(value, indent=2), encoding="utf-8")
    partial.replace(path)


def save_checkpoint(folder: Path, learner: Learner, state: dict[str, Any]) -> None:
    """Replace the resumable checkpoint in one step, so a cut-off cannot damage it."""

    import torch

    partial = folder / "last.partial"
    shutil.rmtree(partial, ignore_errors=True)
    learner.model.save_pretrained(partial)
    torch.save(learner.optimizer.state_dict(), partial / "optimizer.pt")
    _write_json(partial / "state.json", state)
    last = folder / "last"
    shutil.rmtree(last, ignore_errors=True)
    partial.rename(last)


def run(config: dict[str, Any]) -> dict[str, Any]:
    import torch

    folder = Path(config["output_dir"])
    folder.mkdir(parents=True, exist_ok=True)
    last, best = folder / "last", folder / "best"
    if not last.exists() and (folder / "last.partial" / "state.json").exists():
        (folder / "last.partial").rename(last)
    resuming = last.exists()
    sampler = load_policy(
        config, str(last) if resuming else config["sft_adapter_repo"], expand=True, trainable=True
    )
    learner = Learner(sampler.model, config)
    starts = validation_starts(config)

    def validate() -> dict[str, dict[str, float]]:
        return summarize_validation(
            {group: run_episodes(rows, sampler) for group, rows in starts.items()}
        )

    if resuming:
        state = json.loads((last / "state.json").read_text(encoding="utf-8"))
        if state["config"] != config:
            raise RuntimeError(f"{last} was written with other settings; use another output_dir")
        learner.optimizer.load_state_dict(
            torch.load(last / "optimizer.pt", map_location=sampler.model.device)
        )
        print(f"Resuming after update {state['update']}", flush=True)
    else:
        start = validate()
        print(json.dumps({"update": 0, "validation": start}), flush=True)
        state = {
            "config": config, "update": 0, "best_update": 0,
            "validations": [{"update": 0, **start}],
        }
        save_checkpoint(folder, learner, state)
        print("Saved checkpoint", flush=True)
    pool = JourneyPool(config, int(config["seed"]) + state["update"], reserved_suite_states())
    total = int(config["updates"])
    while state["update"] < total and not state.get("stopped"):
        update = state["update"] + 1
        row = train_once(update, pool, sampler, learner, config)
        state["update"] = update
        print(json.dumps(row), flush=True)
        with (folder / "updates.jsonl").open("a", encoding="utf-8") as output:
            output.write(json.dumps(row) + "\n")
        validating = update % int(config["validate_every"]) == 0 or update == total
        if validating:
            scores = validate()
            previous = next(
                item for item in state["validations"] if item["update"] == state["best_update"]
            )
            start = state["validations"][0]
            state["validations"].append({"update": update, **scores})
            print(json.dumps({"update": update, "validation": scores}), flush=True)
            if is_better(scores, previous, start):
                state["best_update"] = update
                shutil.rmtree(best, ignore_errors=True)
                learner.model.save_pretrained(best)
            if scores["standard"]["completed"] < start["standard"]["completed"] - 0.1:
                state["stopped"] = "standard episodes got worse"
        if validating or update % int(config["checkpoint_every"]) == 0:
            save_checkpoint(folder, learner, state)
            print("Saved checkpoint", flush=True)
    summary = {
        "updates": state["update"],
        "stopped": state.get("stopped"),
        "best_update": state["best_update"],
        "validations": state["validations"],
    }
    _write_json(folder / "summary.json", summary)
    print(json.dumps(summary, indent=2), flush=True)
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", type=Path, default=PROJECT_ROOT / "training/rl_config.json")
    parser.add_argument("--output-dir", type=Path)
    args = parser.parse_args()
    config = load_config(args.config)
    if args.output_dir is not None:
        config["output_dir"] = str(args.output_dir)
    summary = run(config)
    if summary["best_update"] == 0:
        print("No checkpoint beat the starting SFT policy on validation.")
        raise SystemExit(2)


if __name__ == "__main__":
    main()
