"""In-process episode rollouts for fast data collection and honest evaluation.

FastAPI is an integration boundary for external agents, not a requirement for
training. Calling the authoritative environment directly removes network
overhead while preserving identical transitions and rewards.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any

from models import JiraTaskAction
from policies import Policy
from server.jira_environment import JiraTaskEnvironment


@dataclass
class StepRecord:
    """Everything needed to audit or train from a single agent decision."""

    step: int
    observation: str
    action: dict[str, Any] | None
    reward: float
    done: bool
    valid_action: bool
    info: dict[str, Any] = field(default_factory=dict)
    raw_response: str | None = None
    policy_error: str | None = None
    used_fallback: bool = False


@dataclass
class EpisodeRollout:
    """Serializable trajectory plus summary metrics for one seeded episode."""

    task_id: str
    seed: int
    policy: str
    steps: list[StepRecord]
    completed: bool
    truncated: bool
    total_reward: float
    mean_reward: float
    invalid_actions: int

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def collect_episode(
    policy: Policy,
    task_id: str,
    seed: int,
    observation_mode: str = "guided",
    environment: JiraTaskEnvironment | None = None,
) -> EpisodeRollout:
    """Run a policy directly against an isolated environment instance.

    Invalid model output consumes a decision but is not replaced by an expert
    action. This prevents evaluation metrics from crediting the safety fallback.
    Pass an unused ``environment`` to roll out a different scenario source.
    """
    # A fresh instance is the isolation boundary: no state crosses episodes.
    env = environment if environment is not None else JiraTaskEnvironment()
    observation = env.reset(
        task_id=task_id,
        seed=seed,
        observation_mode=observation_mode,
    )
    records: list[StepRecord] = []
    history: list[dict[str, Any]] = []
    decision_budget = env.state.max_steps

    for step_number in range(1, decision_budget + 1):
        if env.state.done:
            break
        observation_text = observation.text
        decision = policy.decide(observation_text, history)
        if decision.action is None:
            # Invalid text cannot instantiate the typed action model. Score it
            # explicitly rather than allowing the rule expert to hide the error.
            reward = 0.01
            env.add_idle_credit(reward)
            done = False
            info = {"action_effect": "invalid_policy_output", "reward_reason": decision.error}
        else:
            observation = env.step(JiraTaskAction(**decision.action))
            reward = float(observation.reward or 0.01)
            done = bool(observation.done)
            info = dict(observation.metadata or {})

        record = StepRecord(
            step=step_number,
            observation=observation_text,
            action=decision.action,
            reward=reward,
            done=done,
            valid_action=decision.valid,
            info=info,
            raw_response=decision.raw_response,
            policy_error=decision.error,
            used_fallback=decision.used_fallback,
        )
        records.append(record)
        history.append({"action": decision.action, "reward": reward, "error": decision.error})
        if done:
            break

    rewards = [record.reward for record in records]
    completed = env.state.done and all(ticket.status == "resolved" for ticket in env._tickets)
    return EpisodeRollout(
        task_id=task_id,
        seed=seed,
        policy=policy.name,
        steps=records,
        completed=completed,
        truncated=not completed,
        total_reward=round(sum(rewards), 6),
        mean_reward=round(sum(rewards) / len(rewards), 6) if rewards else 0.0,
        invalid_actions=sum(not record.valid_action for record in records),
    )
