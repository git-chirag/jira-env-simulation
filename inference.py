#!/usr/bin/env python3
"""
inference.py — Jira OpenEnv Agent
=================================
Runs an LLM agent through all Jira tasks and emits structured stdout logs.

Required environment variables:
    API_BASE_URL      LLM API endpoint
    HF_TOKEN          Hugging Face / API key
    MODEL_NAME        Model identifier
    LOCAL_IMAGE_NAME  (optional) Docker image to launch as env server

Stdout format (must not deviate):
    [START] task=<task> env=<benchmark> model=<model>
    [STEP]  step=<n> action=<action> reward=<0.00> done=<true|false> error=<msg|null>
    [END]   success=<true|false> steps=<n> score=<0.000> rewards=<r1,r2,...>
"""

import json
import os
import random
import re
import textwrap
from typing import Any, Dict, List, Optional, Tuple

import requests
from openai import OpenAI

from tasks.definitions import TASKS


API_BASE_URL = os.getenv("API_BASE_URL", "https://router.huggingface.co/v1")
API_KEY = os.getenv("API_KEY") or os.getenv("HF_TOKEN") or os.getenv("OPENAI_API_KEY")
MODEL_NAME = os.environ.get("MODEL_NAME", "gpt-4o-mini")
ENV_BASE_URL = os.getenv("ENV_BASE_URL", "http://localhost:7860")
BENCHMARK = "jira-env"
SUCCESS_SCORE_THRESHOLD = 0.5
TEMPERATURE = 0.0
MAX_TOKENS = 128
HTTP_TIMEOUT = 30
TASK_ORDER = ["easy", "medium", "hard"]
REFERENCE_SEEDS = {"easy": 101, "medium": 202, "hard": 303}
ACTION_NAMES = (
    "assign_ticket",
    "start_work",
    "resolve_ticket",
    "change_priority",
    "add_comment",
)
POLICY_SAFE_LLM = "safe_llm"
POLICY_RANDOM = "random"
FOCUS_LINE_PATTERN = re.compile(r"(?:Recommended|Current) focus:\s*Ticket #(\d+)(.*)", re.IGNORECASE | re.DOTALL)
TICKET_ID_PATTERN = re.compile(r"Ticket #(\d+)", re.IGNORECASE)
TICKET_PRIORITY_PATTERN = "Ticket #{ticket_id} .*? is (\\w+) priority"
EpisodePayload = Dict[str, Any]
FocusContext = Dict[str, Any]
TicketAction = Dict[str, Any]

SYSTEM_PROMPT = textwrap.dedent(
    """
    You are a disciplined Jira workflow assistant.
    You will receive Jira ticket-management observations with assignment,
    status, and priority cues.

    Reason briefly to yourself before answering:
    1. Identify the current focus ticket.
    2. Check whether the focus ticket is blocked, unassigned, or ready to resolve.
    3. Choose the single best next workflow action.

    Choose a ticket and exactly one action: assign_ticket, start_work,
    resolve_ticket, change_priority, or add_comment.

    Reply with exactly one JSON object containing action and ticket_id.
    Include assignee for assign_ticket, priority and reason for
    change_priority, and comment for add_comment.
    Example: {"action":"assign_ticket","ticket_id":1,"assignee":"agent"}
    Do not include explanation or markdown.
    """
).strip()


def log_start(task: str, env: str, model: str):
    print(f"[START] task={task} env={env} model={model}", flush=True)


def log_step(step: int, action: str, reward: float, done: bool, error: Optional[str]):
    error_val = error if error else "null"
    print(f"[STEP] step={step} action={action} reward={reward:.2f} done={str(done).lower()} error={error_val}", flush=True)


def log_end(success: bool, steps: int, score: float, rewards: List[float]):
    rewards_str = ",".join(f"{r:.2f}" for r in rewards)
    print(f"[END] success={str(success).lower()} steps={steps} score={score:.3f} rewards={rewards_str}", flush=True)


def _post_env_json(path: str, payload: Dict[str, Any]) -> EpisodePayload:
    response = requests.post(f"{ENV_BASE_URL}{path}", json=payload, timeout=HTTP_TIMEOUT)
    response.raise_for_status()
    return response.json()


def reset_env(task_name: str, seed: int | None = None) -> EpisodePayload:
    payload: Dict[str, Any] = {"task_id": task_name}
    if seed is not None:
        payload["seed"] = seed
    return _post_env_json("/episodes", payload)


def step_env(episode_id: str, action: TicketAction) -> EpisodePayload:
    return _post_env_json(f"/episodes/{episode_id}/steps", {"action": action})


def delete_env(episode_id: str) -> None:
    response = requests.delete(f"{ENV_BASE_URL}/episodes/{episode_id}", timeout=HTTP_TIMEOUT)
    if response.status_code not in {204, 404}:
        response.raise_for_status()


def extract_focus_context(observation: str) -> FocusContext:
    focus_context: FocusContext = {
        "focus_ticket_id": None,
        "priority": None,
        "blocked": False,
        "unassigned": False,
        "ready_to_resolve": False,
        "reasoning_summary": "default workflow fallback",
    }
    text = observation or ""
    focus_match = FOCUS_LINE_PATTERN.search(text)
    if not focus_match:
        return focus_context

    focus_ticket_id = int(focus_match.group(1))
    focus_context["focus_ticket_id"] = focus_ticket_id
    focus_tail = focus_match.group(2).lower()
    focus_context["blocked"] = "blocked until" in focus_tail
    focus_context["unassigned"] = "currently unassigned" in focus_tail
    focus_context["ready_to_resolve"] = "ready to close" in focus_tail or "ready to resolve" in focus_tail

    ticket_match = re.search(
        TICKET_PRIORITY_PATTERN.format(ticket_id=focus_ticket_id),
        text,
        re.IGNORECASE,
    )
    if ticket_match:
        focus_context["priority"] = ticket_match.group(1).lower()

    if focus_context["blocked"]:
        focus_context["reasoning_summary"] = f"focus #{focus_ticket_id} is blocked"
    elif focus_context["unassigned"]:
        focus_context["reasoning_summary"] = f"focus #{focus_ticket_id} is unassigned"
    elif focus_context["ready_to_resolve"]:
        focus_context["reasoning_summary"] = f"focus #{focus_ticket_id} is ready to resolve"
    else:
        focus_context["reasoning_summary"] = f"focus #{focus_ticket_id} needs workflow progress"

    return focus_context


def choose_rule_based_action(observation: str) -> str:
    text = observation.lower()
    focus_text = re.split(r"(?:recommended|current) focus:", text, maxsplit=1)[-1]

    if "unassigned" in focus_text or "none are assigned yet" in text or "no ticket is assigned yet" in text:
        return "assign_ticket"
    if "needs active work before it can be resolved" in text or "move it into active work before trying to close it" in text:
        return "start_work"
    if "ready to resolve" in focus_text or "ready to close" in focus_text or "can be resolved safely" in focus_text:
        return "resolve_ticket"
    if "complete the work cleanly" in text:
        return "resolve_ticket"
    if "best next move starts progress" in text or "best move starts execution" in text:
        return "assign_ticket"
    if "blocked until" in focus_text:
        return "add_comment"

    return "assign_ticket"


def normalize_action(text: str) -> Optional[TicketAction]:
    candidate = (text or "").strip()
    if candidate.startswith("```"):
        candidate = re.sub(r"^```(?:json)?\s*|\s*```$", "", candidate, flags=re.IGNORECASE)
    try:
        payload = json.loads(candidate)
    except (json.JSONDecodeError, TypeError):
        return None

    if not isinstance(payload, dict):
        return None
    action_name = str(payload.get("action", "")).strip().lower()
    ticket_id = payload.get("ticket_id")
    if action_name not in ACTION_NAMES or not isinstance(ticket_id, int):
        return None

    normalized: TicketAction = {"action": action_name, "ticket_id": ticket_id}
    for field in ("assignee", "priority", "comment", "reason"):
        value = payload.get(field)
        if isinstance(value, str) and value.strip():
            normalized[field] = value.strip()
    if "priority" in normalized and normalized["priority"].lower() not in {"low", "medium", "high"}:
        normalized.pop("priority")
    return normalized


def extract_ticket_ids(observation: str) -> list[int]:
    return sorted({int(match) for match in TICKET_ID_PATTERN.findall(observation or "")})


def build_action_payload(action_name: str, ticket_id: int) -> TicketAction:
    payload: TicketAction = {"action": action_name, "ticket_id": ticket_id}
    if action_name == "assign_ticket":
        payload["assignee"] = "agent"
    elif action_name == "change_priority":
        payload.update(
            priority="high",
            reason="Escalated by the baseline policy because the ticket is approaching SLA risk.",
        )
    elif action_name == "add_comment":
        payload["comment"] = "Investigating the selected ticket and documenting current risk."
    return payload


def action_is_plausible(action: TicketAction, observation: str) -> bool:
    action_name = action["action"]
    ticket_id = action["ticket_id"]
    ticket_line = next(
        (
            line.lower()
            for line in (observation or "").splitlines()
            if line.lower().startswith(f"ticket #{ticket_id} ")
        ),
        "",
    )
    if not ticket_line or "already resolved" in ticket_line:
        return False
    if action_name == "assign_ticket":
        return bool(action.get("assignee")) and "currently unassigned" in ticket_line
    if action_name == "start_work":
        return "needs active work" in ticket_line and "blocked until" not in ticket_line
    if action_name == "resolve_ticket":
        return "ready to resolve" in ticket_line and "blocked until" not in ticket_line
    if action_name == "change_priority":
        return bool(action.get("priority") and action.get("reason"))
    if action_name == "add_comment":
        return bool(action.get("comment"))
    return False


def allowed_actions_for_observation(observation: str) -> tuple[str, ...]:
    text = observation.lower()
    focus_text = re.split(r"(?:recommended|current) focus:", text, maxsplit=1)[-1]
    if "currently unassigned" in focus_text:
        return ("assign_ticket", "add_comment")
    if "needs active work before it can be resolved" in text or "move it into active work before trying to close it" in text:
        return ("start_work", "add_comment")
    if "ready to resolve" in focus_text or "ready to close" in focus_text or "complete the work cleanly" in focus_text:
        return ("resolve_ticket", "add_comment")
    if "blocked until" in focus_text:
        return ("add_comment", "change_priority", "assign_ticket")
    return ACTION_NAMES


def choose_random_action(observation: str, rng: random.Random) -> str:
    allowed_actions = allowed_actions_for_observation(observation)
    return rng.choice(list(allowed_actions))


def get_model_suggestion(client: OpenAI, observation: str, decision_history: List[str]) -> Optional[TicketAction]:
    focus_context = extract_focus_context(observation)
    history_block = "\n".join(decision_history[-3:]) if decision_history else "None"
    user_prompt = (
        f"Current Jira observation:\n{observation}\n\n"
        f"Focus analysis:\n"
        f"- focus_ticket_id: {focus_context['focus_ticket_id']}\n"
        f"- priority: {focus_context['priority']}\n"
        f"- blocked: {focus_context['blocked']}\n"
        f"- unassigned: {focus_context['unassigned']}\n"
        f"- ready_to_resolve: {focus_context['ready_to_resolve']}\n\n"
        f"Previous decisions this episode:\n{history_block}\n\n"
        f"Your decision:"
    )

    try:
        completion = client.chat.completions.create(
            model=MODEL_NAME,
            messages=[
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": user_prompt},
            ],
            temperature=TEMPERATURE,
            max_tokens=MAX_TOKENS,
            stream=False,
        )

        return normalize_action(completion.choices[0].message.content or "")
    except Exception:
        return None


def choose_action(client: OpenAI, observation: str, decision_history: List[str]) -> TicketAction:
    allowed_actions = allowed_actions_for_observation(observation)
    rule_action = choose_rule_based_action(observation)
    model_action = get_model_suggestion(client, observation, decision_history)
    context = extract_focus_context(observation)
    focus_ticket_id = context.get("focus_ticket_id")
    visible_ticket_ids = extract_ticket_ids(observation)

    if model_action and model_action.get("ticket_id") in visible_ticket_ids and action_is_plausible(model_action, observation):
        return model_action
    selected_action = rule_action if rule_action in allowed_actions else allowed_actions[0]
    selected_ticket_id = int(focus_ticket_id or (visible_ticket_ids[0] if visible_ticket_ids else 1))
    return build_action_payload(selected_action, selected_ticket_id)


def choose_action_with_context(
    client: OpenAI,
    observation: str,
    decision_history: List[str],
    policy: str,
    rng: Optional[random.Random] = None,
) -> Tuple[TicketAction, FocusContext]:
    context = extract_focus_context(observation)
    if policy == POLICY_RANDOM:
        random_source = rng or random.Random(42)
        action_name = choose_random_action(observation, random_source)
        visible_ticket_ids = extract_ticket_ids(observation)
        ticket_id = random_source.choice(visible_ticket_ids) if visible_ticket_ids else 1
        action = build_action_payload(action_name, ticket_id)
        context["reasoning_summary"] = (
            f"{context['reasoning_summary']}; random policy selected {action_name} on ticket #{ticket_id}"
        )
        return action, context

    action = choose_action(client, observation, decision_history)
    context["reasoning_summary"] = (
        f"{context['reasoning_summary']}; safe policy selected {action['action']} "
        f"on ticket #{action['ticket_id']}"
    )
    return action, context


def run_task(
    client: OpenAI,
    task_name: str,
    policy: str = POLICY_SAFE_LLM,
    rng: Optional[random.Random] = None,
) -> EpisodePayload:
    rewards: List[float] = []
    decision_history: List[str] = []
    resolved_order: List[int] = []
    steps_taken = 0
    score = 0.01
    success = False
    max_steps = len(TASKS[task_name]["steps"])
    run_error: Optional[str] = None
    episode_id: Optional[str] = None

    log_start(task=task_name, env=BENCHMARK, model=MODEL_NAME)

    try:
        episode_response = reset_env(task_name, seed=REFERENCE_SEEDS[task_name])
        episode_id = str(episode_response["episode_id"])

        for step in range(1, max_steps + 1):
            if bool(episode_response.get("done", False)):
                break

            observation_text = episode_response.get("observation", {}).get("text", "")
            action_payload, focus_context = choose_action_with_context(
                client,
                observation_text,
                decision_history,
                policy,
                rng=rng,
            )
            action_str = str(action_payload["action"])
            error: Optional[str] = None

            try:
                episode_response = step_env(episode_id, action_payload)
                reward = float(episode_response.get("reward")) if episode_response.get("reward") is not None else 0.01
                done = bool(episode_response.get("done", False))
            except requests.RequestException as exc:
                error = str(exc)
                reward = 0.01
                done = True

            rewards.append(reward)
            steps_taken = step
            action_log = json.dumps(action_payload, separators=(",", ":"))
            log_step(step=step, action=action_log, reward=reward, done=done, error=error)
            if action_str == "resolve_ticket" and reward >= 0.5:
                resolved_order.append(int(action_payload["ticket_id"]))
            decision_history.append(
                f"Step {step}: {focus_context.get('reasoning_summary', 'n/a')} -> {action_log} -> reward {reward:.2f}"
            )

            if done:
                break

        if rewards:
            score = sum(rewards) / len(rewards)
            score = max(0.01, min(score, 0.99))
        success = score >= SUCCESS_SCORE_THRESHOLD
    except requests.RequestException as exc:
        run_error = str(exc)
    finally:
        log_end(success=success, steps=steps_taken, score=score, rewards=rewards)
        if episode_id:
            try:
                delete_env(episode_id)
            except requests.RequestException:
                pass

    return {
        "task": task_name,
        "policy": policy,
        "success": success,
        "score": score,
        "steps": steps_taken,
        "max_steps": max_steps,
        "total_reward": round(sum(rewards), 3),
        "rewards": rewards,
        "resolved_order": resolved_order,
        "efficiency": round(steps_taken / max_steps, 3) if max_steps else 0.0,
        "error": run_error,
    }


def run_llm_agent(client: OpenAI) -> List[EpisodePayload]:
    return [run_task(client, task_name, policy=POLICY_SAFE_LLM) for task_name in TASK_ORDER]


def run_random_agent(seed: int = 42) -> List[EpisodePayload]:
    rng = random.Random(seed)
    client = OpenAI(base_url=API_BASE_URL, api_key=API_KEY)
    try:
        return [run_task(client, task_name, policy=POLICY_RANDOM, rng=rng) for task_name in TASK_ORDER]
    finally:
        client.close()


def compare_agents(seed: int = 42) -> Dict[str, List[EpisodePayload]]:
    client = OpenAI(base_url=API_BASE_URL, api_key=API_KEY)
    try:
        llm_results = run_llm_agent(client)
    finally:
        client.close()
    random_results = run_random_agent(seed=seed)
    return {
        "safe_llm": llm_results,
        "random": random_results,
    }


def main() -> None:
    if not API_KEY:
        raise RuntimeError("Set API_KEY, HF_TOKEN, or OPENAI_API_KEY before running inference.py")

    client = OpenAI(base_url=API_BASE_URL, api_key=API_KEY)
    try:
        for task_name in TASK_ORDER:
            run_task(client, task_name, policy=POLICY_SAFE_LLM)
    finally:
        client.close()


if __name__ == "__main__":
    main()
