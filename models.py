"""Typed messages exchanged between agents, OpenEnv, and the HTTP API.

These models define the public contract. They intentionally contain no workflow
logic: the environment decides whether a well-formed action is legal in the
current state.
"""

from typing import List, Literal

from openenv.core.env_server.types import Action, Observation, State
from pydantic import BaseModel


class JiraTaskAction(Action):
    """One agent-selected Jira operation and its action-specific arguments."""

    action: Literal[
        "assign_ticket",
        "start_work",
        "resolve_ticket",
        "change_priority",
        "add_comment",
    ]
    ticket_id: int
    assignee: str | None = None
    priority: Literal["low", "medium", "high"] | None = None
    comment: str | None = None
    reason: str | None = None


class JiraStepRequest(BaseModel):
    """Canonical REST body; the action remains nested for a stable API schema."""

    action: JiraTaskAction


class JiraEpisodeStepRequest(JiraStepRequest):
    """OpenEnv compatibility body where the episode id cannot live in the URL."""

    episode_id: str


class JiraResetRequest(BaseModel):
    """Episode creation options; a seed makes a generated scenario reproducible.

    Neutral observations carry ticket facts only. Guided mode adds recommended
    next moves and exists solely to reproduce the original hint-bearing runs.
    """

    task_id: Literal["easy", "medium", "hard"] = "easy"
    seed: int | None = None
    observation_mode: Literal["neutral", "guided"] = "neutral"


class JiraTaskObservation(Observation):
    """Text shown to a language model plus fields required by OpenEnv."""

    text: str
    task_id: str


class JiraTaskState(State):
    """Compact server-side episode state exposed for inspection and debugging."""

    task_id: str
    seed: int | None = None
    step: int
    max_steps: int
    history: List[str]
    done: bool
