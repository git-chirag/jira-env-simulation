"""The production Jira environment started from evaluation-only OOD scenarios."""

from __future__ import annotations

from typing import Any, Optional

from models import JiraTaskAction, JiraTaskObservation
from server.jira_environment import JiraTaskEnvironment
from tasks.ood_scenarios import build_ood_scenario, render_observation


class OODJiraEnvironment(JiraTaskEnvironment):
    """Change the starting state and the wording; inherit every rule and reward."""

    def __init__(self, family: str) -> None:
        super().__init__()
        self._family = family
        self._details: dict[int, str] = {}
        self._last_result: str | None = None

    def _build_scenario(self, task_id: str, seed: Optional[int]) -> tuple[dict[str, Any], int]:
        if seed is None:
            raise ValueError("OOD episodes need an explicit reserved seed")
        scenario = build_ood_scenario(self._family, seed)
        if task_id != scenario["task_id"]:
            raise ValueError(f"{self._family} seed {seed} is graded as {scenario['task_id']!r}")
        self._details = {
            ticket["id"]: ticket.get("detail", "") for ticket in scenario["initial_tickets"]
        }
        self._last_result = None
        return scenario, seed

    def reset(
        self, seed: Optional[int] = None, episode_id: Optional[str] = None, **kwargs: Any
    ) -> JiraTaskObservation:
        kwargs["observation_mode"] = "neutral"
        observation = super().reset(seed=seed, episode_id=episode_id, **kwargs)
        failed_action = self._task_def["failed_action"]
        if failed_action is None:
            return observation
        # Make the mistake for real, so the notice and the used step are genuine.
        observation = self.step(JiraTaskAction(**failed_action))
        return JiraTaskObservation(
            text=observation.text, task_id=observation.task_id, metadata={"seed": self._seed}
        )

    def step(self, action: JiraTaskAction) -> JiraTaskObservation:
        if self._done:
            return super().step(action)
        skipped_urgent_work = self._has_higher_priority_ready_ticket(
            self._get_ticket(action.ticket_id)
        )
        # Only episodes that open with a failure show results. The text is built
        # inside ``super().step``, before the effect is known, so rebuild it.
        observation = super().step(action)
        metadata = {**(observation.metadata or {}), "skipped_urgent_work": skipped_urgent_work}
        if self._task_def["failed_action"] is not None:
            self._last_result = (
                f"{action.action} on {action.ticket_id}: {metadata['action_effect']}"
            )
        return JiraTaskObservation(
            text="" if self._done else self._build_neutral_observation(),
            task_id=observation.task_id,
            reward=observation.reward,
            done=observation.done,
            metadata=metadata,
        )

    def canonical_observation(self) -> str:
        """Current state in the training grammar, for the scripted baselines."""

        return super()._build_neutral_observation()

    def _build_neutral_observation(self) -> str:
        renderer = self._task_def["renderer"]
        if renderer == "canonical":
            text = self.canonical_observation()
        else:
            tickets = [
                {
                    "id": ticket.id,
                    "title": ticket.title,
                    "priority": ticket.priority,
                    "status": ticket.status,
                    "assigned_to": ticket.assigned_to,
                    "blockers": self._dependencies.get(ticket.id, []),
                    "detail": self._details[ticket.id],
                }
                for ticket in self._tickets
            ]
            text = render_observation(renderer, tickets, self._step_idx, len(self._task_def["steps"]))
        if self._last_result:
            text += f"\nResult of the previous action: {self._last_result}."
        return text
