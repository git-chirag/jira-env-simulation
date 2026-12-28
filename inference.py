#!/usr/bin/env python3
"""Run Jira policies through the HTTP environment.

This file is intentionally only an inference/HTTP runner. Policy logic lives in
``policies.py`` and reusable training/evaluation rollouts live in ``rollouts.py``.
"""

from __future__ import annotations

import argparse
import json
import os
import random
from typing import Any

import requests
from openai import OpenAI

from policies import (
    GuardedLLMPolicy,
    HostedLLMPolicy,
    Policy,
    RandomPolicy,
    RuleBasedPolicy,
    build_action_payload,
    normalize_action,
)
from tasks.definitions import TASKS


API_BASE_URL = os.getenv("API_BASE_URL", "https://router.huggingface.co/v1")
API_KEY = os.getenv("API_KEY") or os.getenv("HF_TOKEN") or os.getenv("OPENAI_API_KEY")
MODEL_NAME = os.getenv("MODEL_NAME", "gpt-4o-mini")
ENV_BASE_URL = os.getenv("ENV_BASE_URL", "http://localhost:7860")
HTTP_TIMEOUT = 30
TASK_ORDER = ("easy", "medium", "hard")
REFERENCE_SEEDS = {"easy": 101, "medium": 202, "hard": 303}
POLICY_RAW_LLM = "raw_llm"
POLICY_SAFE_LLM = "safe_llm"
POLICY_RULE = "rule"
POLICY_RANDOM = "random"

EpisodePayload = dict[str, Any]


# These three log shapes were retained from the hackathon validator contract.
def log_start(task: str, env: str, model: str) -> None:
    print(f"[START] task={task} env={env} model={model}", flush=True)


def log_step(step: int, action: str, reward: float, done: bool, error: str | None) -> None:
    print(
        f"[STEP] step={step} action={action} reward={reward:.2f} "
        f"done={str(done).lower()} error={error or 'null'}",
        flush=True,
    )


def log_end(success: bool, steps: int, score: float, rewards: list[float]) -> None:
    rewards_text = ",".join(f"{reward:.2f}" for reward in rewards)
    print(
        f"[END] success={str(success).lower()} steps={steps} "
        f"score={score:.3f} rewards={rewards_text}",
        flush=True,
    )


def _post_env_json(path: str, payload: dict[str, Any]) -> EpisodePayload:
    """Call the deployed environment, raising on transport or HTTP failure."""

    response = requests.post(f"{ENV_BASE_URL}{path}", json=payload, timeout=HTTP_TIMEOUT)
    response.raise_for_status()
    return response.json()


def reset_env(task_name: str, seed: int | None = None) -> EpisodePayload:
    # Request neutral explicitly so scores never depend on the server default.
    payload: dict[str, Any] = {"task_id": task_name, "observation_mode": "neutral"}
    if seed is not None:
        payload["seed"] = seed
    return _post_env_json("/episodes", payload)


def step_env(episode_id: str, action: dict[str, Any]) -> EpisodePayload:
    return _post_env_json(f"/episodes/{episode_id}/steps", {"action": action})


def delete_env(episode_id: str) -> None:
    response = requests.delete(f"{ENV_BASE_URL}/episodes/{episode_id}", timeout=HTTP_TIMEOUT)
    if response.status_code not in {204, 404}:
        response.raise_for_status()


def create_policy(name: str, client: OpenAI | None = None, seed: int = 42) -> Policy:
    """Construct a policy while only requiring credentials for LLM policies."""

    if name == POLICY_RULE:
        return RuleBasedPolicy()
    if name == POLICY_RANDOM:
        return RandomPolicy(seed)
    if name in {POLICY_RAW_LLM, POLICY_SAFE_LLM}:
        if client is None:
            raise ValueError(f"{name} requires an LLM client")
        raw = HostedLLMPolicy(client, MODEL_NAME)
        return raw if name == POLICY_RAW_LLM else GuardedLLMPolicy(raw)
    raise ValueError(f"Unknown policy: {name}")


def run_task(
    client: OpenAI | None,
    task_name: str,
    policy: str | Policy = POLICY_RAW_LLM,
    rng: random.Random | None = None,
) -> EpisodePayload:
    """Run one HTTP episode.

    Raw invalid LLM output receives 0.01 and consumes a decision. It is not
    replaced by a rule action, so model metrics remain attributable to the model.
    """
    if isinstance(policy, str):
        policy_object = create_policy(policy, client, seed=(rng.randint(0, 2**31 - 1) if rng else 42))
    else:
        policy_object = policy

    rewards: list[float] = []
    history: list[dict[str, Any]] = []
    episode_id: str | None = None
    response: EpisodePayload = {}
    completed = False
    run_error: str | None = None
    max_decisions = len(TASKS[task_name]["steps"])
    model_label = MODEL_NAME if "llm" in policy_object.name else policy_object.name
    log_start(task_name, "jira-env", model_label)

    try:
        response = reset_env(task_name, REFERENCE_SEEDS[task_name])
        episode_id = str(response["episode_id"])
        for step_number in range(1, max_decisions + 1):
            if response.get("done"):
                completed = True
                break
            observation = response.get("observation", {}).get("text", "")
            decision = policy_object.decide(observation, history)
            error = decision.error
            # A malformed raw-model answer must not be repaired during evaluation.
            # It consumes the outer decision budget while leaving env state intact.
            if decision.action is None:
                reward = 0.01
                done = False
                action_log = decision.raw_response or "<invalid-model-output>"
            else:
                try:
                    response = step_env(episode_id, decision.action)
                    reward = float(response.get("reward") or 0.01)
                    done = bool(response.get("done"))
                except requests.RequestException as exc:
                    reward, done, error = 0.01, True, str(exc)
                action_log = json.dumps(decision.action, separators=(",", ":"))

            rewards.append(reward)
            history.append(
                {
                    "action": decision.action,
                    "reward": reward,
                    "error": error,
                    "used_fallback": decision.used_fallback,
                }
            )
            log_step(step_number, action_log, reward, done, error)
            if done:
                completed = bool(response.get("done"))
                break
    except requests.RequestException as exc:
        run_error = str(exc)
    finally:
        score = sum(rewards) / len(rewards) if rewards else 0.0
        log_end(completed, len(rewards), score, rewards)
        if episode_id:
            try:
                delete_env(episode_id)
            except requests.RequestException:
                pass

    return {
        "task": task_name,
        "policy": policy_object.name,
        "success": completed,
        "score": round(sum(rewards) / len(rewards), 6) if rewards else 0.0,
        "steps": len(rewards),
        "max_steps": max_decisions,
        "total_reward": round(sum(rewards), 6),
        "rewards": rewards,
        "invalid_actions": sum(item["action"] is None for item in history),
        "fallback_actions": sum(bool(item["used_fallback"]) for item in history),
        "error": run_error,
    }


def run_llm_agent(client: OpenAI, guarded: bool = False) -> list[EpisodePayload]:
    name = POLICY_SAFE_LLM if guarded else POLICY_RAW_LLM
    return [run_task(client, task_name, policy=name) for task_name in TASK_ORDER]


def run_random_agent(seed: int = 42) -> list[EpisodePayload]:
    rng = random.Random(seed)
    return [run_task(None, task_name, policy=POLICY_RANDOM, rng=rng) for task_name in TASK_ORDER]


def compare_agents(seed: int = 42) -> dict[str, list[EpisodePayload]]:
    """Compare the unguarded model with a random lower-bound baseline."""

    if not API_KEY:
        raise RuntimeError("Set API_KEY, HF_TOKEN, or OPENAI_API_KEY for LLM comparison")
    client = OpenAI(base_url=API_BASE_URL, api_key=API_KEY)
    try:
        raw_results = run_llm_agent(client, guarded=False)
    finally:
        client.close()
    return {"raw_llm": raw_results, "random": run_random_agent(seed)}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--policy",
        choices=(POLICY_RAW_LLM, POLICY_SAFE_LLM, POLICY_RULE, POLICY_RANDOM),
        default=os.getenv("POLICY", POLICY_RAW_LLM),
    )
    parser.add_argument("--task", choices=TASK_ORDER, action="append")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    needs_llm = args.policy in {POLICY_RAW_LLM, POLICY_SAFE_LLM}
    if needs_llm and not API_KEY:
        raise RuntimeError("Set API_KEY, HF_TOKEN, or OPENAI_API_KEY for an LLM policy")
    client = OpenAI(base_url=API_BASE_URL, api_key=API_KEY) if needs_llm else None
    try:
        policy = create_policy(args.policy, client, args.seed)
        for task_name in args.task or TASK_ORDER:
            run_task(client, task_name, policy=policy)
    finally:
        if client:
            client.close()


if __name__ == "__main__":
    main()
