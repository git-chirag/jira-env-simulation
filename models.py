from typing import List, Literal

from openenv.core.env_server.types import Action, Observation, State
from pydantic import BaseModel


class JiraTaskAction(Action):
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
    action: JiraTaskAction


class JiraEpisodeStepRequest(JiraStepRequest):
    episode_id: str


class JiraResetRequest(BaseModel):
    task_id: Literal["easy", "medium", "hard"] = "easy"
    seed: int | None = None


class JiraTaskObservation(Observation):
    text: str
    task_id: str


class JiraTaskState(State):
    task_id: str
    seed: int | None = None
    step: int
    max_steps: int
    history: List[str]
    done: bool
