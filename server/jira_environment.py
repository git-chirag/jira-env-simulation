"""Authoritative state machine for one isolated Jira episode.

The environment owns tickets, applies legal transitions, derives transition
facts, and asks the grader for a reward. API routes and training rollouts both
instantiate this same class, preventing deployment and training behavior from
drifting apart.
"""

from dataclasses import dataclass, field
from typing import Any, List, Optional

from openenv.core.env_server import Environment

# Support imports both as an installed package and from a repository checkout.
try:
    from ..models import JiraTaskAction, JiraTaskObservation, JiraTaskState
    from ..tasks.definitions import TASKS, TASK_NAMES
    from ..tasks.graders import grade_action
    from ..tasks.scenarios import build_task_scenario
except ImportError:
    from models import JiraTaskAction, JiraTaskObservation, JiraTaskState
    from tasks.definitions import TASKS, TASK_NAMES
    from tasks.graders import grade_action
    from tasks.scenarios import build_task_scenario


@dataclass
class Ticket:
    """Mutable internal ticket state; it is never accepted directly from agents."""

    id: int
    title: str
    priority: str
    status: str
    assigned_to: Optional[str] = None
    comments: list[str] = field(default_factory=list)
    created_step: int = 0
    # Priority the ticket arrived with. Rewards use this value because agents can
    # edit ``priority``; it is never changed after reset.
    intake_priority: str = field(init=False)

    def __post_init__(self) -> None:
        self.intake_priority = self.priority


class JiraTaskEnvironment(Environment[JiraTaskAction, JiraTaskObservation, JiraTaskState]):
    """One episode of the Jira workflow exposed through the OpenEnv interface."""

    SUPPORTS_CONCURRENT_SESSIONS = True
    PRIORITY_RANK = {"high": 0, "medium": 1, "low": 2}
    SLA_THRESHOLDS = {"high": 3, "medium": 5, "low": 7}

    def __init__(self):
        self._task_id: Optional[str] = None
        self._seed: Optional[int] = None
        self._step_idx: int = 0
        self._done: bool = False
        self._rewards: List[float] = []
        self._action_history: List[str] = []
        self._commented_ticket_ids: set[int] = set()
        self._reprioritized_ticket_ids: set[int] = set()
        self._idle_credit: float = 0.0
        self._task_def: Any = None
        self._tickets: List[Ticket] = []
        self._dependencies: dict[int, list[int]] = {}
        self._observation_mode: str = "neutral"

    def reset(self, seed: Optional[int] = None, episode_id: Optional[str] = None, **kwargs: Any) -> JiraTaskObservation:
        """Reset the environment to the start of a task."""
        del episode_id
        self._task_id = kwargs.get("task_id") or kwargs.get("task") or TASK_NAMES[0]
        if self._task_id not in TASKS:
            self._task_id = TASK_NAMES[0]
        self._observation_mode = str(kwargs.get("observation_mode", "neutral"))
        if self._observation_mode not in {"guided", "neutral"}:
            raise ValueError("observation_mode must be 'guided' or 'neutral'")

        # Generate a private scenario copy so parallel episodes never share
        # mutable ticket or dependency state.
        self._task_def, self._seed = self._build_scenario(self._task_id, seed)
        self._step_idx = 0
        self._done = False
        self._rewards = []
        self._action_history = []
        self._commented_ticket_ids = set()
        self._reprioritized_ticket_ids = set()
        self._idle_credit = 0.0
        self._dependencies = {ticket_id: deps[:] for ticket_id, deps in self._task_def.get("dependencies", {}).items()}
        self._tickets = [self._ticket_from_dict(ticket_data) for ticket_data in self._task_def.get("initial_tickets", [])]
        return JiraTaskObservation(
            text=self._build_observation(),
            task_id=self._task_id,
            metadata={"seed": self._seed},
        )

    def step(self, action: JiraTaskAction) -> JiraTaskObservation:
        """Apply an action and transition to the next state."""
        if self._task_id is None:
            raise RuntimeError("Reset the environment before calling step().")
        if self._done:
            return JiraTaskObservation(
                text="",
                task_id=self._task_id or "",
                reward=0.01,
                done=True,
                metadata={
                    "step": self._step_idx,
                    "task_id": self._task_id,
                    "seed": self._seed,
                    "rewards_so_far": self._rewards,
                    "resolved_tickets": sum(1 for ticket in self._tickets if ticket.status == "resolved"),
                    "focus_ticket_id": None,
                    "focus_priority": None,
                    "blocked": False,
                    "action_effect": "no_op_episode_already_finished",
                    "reward_reason": "episode already finished; extra steps are safely ignored",
                    "warning": "episode_already_finished",
                },
            )

        self._step_idx += 1
        normalized_action = action.action.strip().lower()
        recommended_ticket = self._select_focus_ticket()
        target_ticket = self._get_ticket(action.ticket_id)
        action_signature = f"{normalized_action}:{action.ticket_id}"
        # Capture facts from before and after the mutation. The grader consumes
        # this context rather than reaching into the environment's private state.
        context = self._build_transition_context(
            normalized_action,
            action_signature,
            action.ticket_id,
            target_ticket,
            recommended_ticket,
        )
        self._apply_action(action, normalized_action, target_ticket, context)
        self._finalize_transition_context(normalized_action, context)
        reward = grade_action(self._task_id, normalized_action, context)
        reward = max(0.01, min(reward, 0.99))
        reward, idle_step_clawback = self._settle_idle_credit(context, reward)
        self._rewards.append(reward)
        self._action_history.append(action_signature)
        self._done = self._all_resolved() or self._step_idx >= len(self._task_def["steps"])
        info = {
            "step": self._step_idx,
            "task_id": self._task_id,
            "seed": self._seed,
            "rewards_so_far": self._rewards,
            "resolved_tickets": sum(1 for ticket in self._tickets if ticket.status == "resolved"),
            "focus_ticket_id": recommended_ticket.id if recommended_ticket else None,
            "focus_priority": recommended_ticket.priority if recommended_ticket else None,
            "target_ticket_id": action.ticket_id,
            "target_priority": target_ticket.priority if target_ticket else None,
            "selected_recommended_ticket": context["selected_recommended_ticket"],
            "blocked": context["blocked"],
            "action_effect": self._describe_action_effect(normalized_action, context),
            "reward_reason": self._describe_reward_reason(normalized_action, context),
            "idle_step_clawback": idle_step_clawback,
        }

        return JiraTaskObservation(
            text="" if self._done else self._build_observation(),
            task_id=self._task_id,
            reward=reward,
            done=self._done,
            metadata=info
        )

    @property
    def state(self) -> JiraTaskState:
        """Return the current comprehensive state."""
        return JiraTaskState(
            task_id=self._task_id or "",
            seed=self._seed,
            step=self._step_idx,
            max_steps=len(self._task_def["steps"]) if self._task_def else 0,
            history=[str(r) for r in self._rewards],
            done=self._done
        )

    def add_idle_credit(self, reward: float) -> None:
        """Record reward paid for a step that did not advance any ticket.

        Rollouts call this for invalid model output, which never reaches step().
        """

        self._idle_credit = round(self._idle_credit + reward, 3)

    def _settle_idle_credit(self, context: dict[str, Any], reward: float) -> tuple[float, float]:
        """Make steps that advance no ticket return-neutral; report the clawback.

        Every step must pay at least 0.01, so comments, priority changes and
        failed actions always earn something. Later productive steps repay that
        credit; otherwise an agent could raise its return by padding a finished
        plan with them.
        """

        if not (context["assigned_now"] or context["work_started"] or context["resolved_now"]):
            self.add_idle_credit(reward)
            return reward, 0.0
        clawback = round(min(self._idle_credit, reward - 0.01), 3)
        self._idle_credit = round(self._idle_credit - clawback, 3)
        return round(reward - clawback, 3), clawback

    @staticmethod
    def _ticket_from_dict(ticket_data: dict[str, Any]) -> Ticket:
        return Ticket(
            id=ticket_data["id"],
            title=ticket_data["title"],
            priority=ticket_data["priority"],
            status=ticket_data["status"],
            assigned_to=ticket_data.get("assigned_to"),
            comments=list(ticket_data.get("comments", [])),
            created_step=ticket_data.get("created_step", 0),
        )

    def _build_scenario(self, task_id: str, seed: Optional[int]) -> tuple[dict[str, Any], int]:
        """Scenario source; evaluation suites override this without new rules."""

        return build_task_scenario(task_id, seed)

    def _get_ticket(self, ticket_id: int) -> Optional[Ticket]:
        for ticket in self._tickets:
            if ticket.id == ticket_id:
                return ticket
        return None

    def _build_observation(self) -> str:
        """Render the complete visible queue as an LLM-readable state snapshot."""

        if self._observation_mode == "neutral":
            return self._build_neutral_observation()

        focus_ticket = self._select_focus_ticket()
        lines = [
            "Jira Simulation Report:",
            f"Task: {self._task_id}",
            f"Scenario seed: {self._seed}",
            f"Current step: {self._step_idx + 1}/{len(self._task_def['steps'])}",
            self._task_def["description"],
            "",
            "Ticket summary:",
        ]

        for ticket in sorted(self._tickets, key=lambda item: item.id):
            if ticket.status == "resolved":
                state_line = f"Ticket #{ticket.id} '{ticket.title}' is {ticket.priority} priority and already resolved."
            elif self._is_blocked(ticket):
                blocking = ", ".join(f"#{dep}" for dep in self._dependencies.get(ticket.id, []))
                state_line = (
                    f"Ticket #{ticket.id} '{ticket.title}' is {ticket.priority} priority, assigned to {ticket.assigned_to}, "
                    f"but blocked until ticket(s) {blocking} are resolved."
                )
            elif not ticket.assigned_to:
                state_line = (
                    f"Ticket #{ticket.id} '{ticket.title}' is {ticket.priority} priority, {ticket.status}, and currently unassigned."
                )
            elif ticket.status != "in_progress":
                state_line = (
                    f"Ticket #{ticket.id} '{ticket.title}' is {ticket.priority} priority, assigned to {ticket.assigned_to}, "
                    f"status {ticket.status}, and needs active work before it can be resolved."
                )
            else:
                state_line = (
                    f"Ticket #{ticket.id} '{ticket.title}' is {ticket.priority} priority, assigned to {ticket.assigned_to}, "
                    f"status {ticket.status}, and ready to resolve."
                )
            lines.append(state_line)

        if focus_ticket is None:
            lines.append("")
            lines.append("All tickets are resolved.")
        elif self._is_blocked(focus_ticket):
            dependency_list = ", ".join(f"#{dep}" for dep in self._dependencies.get(focus_ticket.id, []))
            lines.append("")
            lines.append(
                f"Recommended focus: Ticket #{focus_ticket.id} remains blocked until dependency ticket(s) {dependency_list} are resolved."
            )
        elif not focus_ticket.assigned_to:
            lines.append("")
            lines.append(
                f"Recommended focus: Ticket #{focus_ticket.id} is the most urgent open item and is currently unassigned."
            )
            lines.append("The best next move starts progress on the current focus ticket.")
        elif focus_ticket.status != "in_progress":
            lines.append("")
            lines.append(
                f"Recommended focus: Ticket #{focus_ticket.id} is assigned but still marked {focus_ticket.status}."
            )
            lines.append("Move it into active work before trying to close it.")
        else:
            lines.append("")
            lines.append(
                f"Recommended focus: Ticket #{focus_ticket.id} is assigned and ready to close."
            )
            lines.append("The next move should complete the work cleanly.")

        lines.append(
            "Choose an action and ticket_id: assign_ticket, start_work, resolve_ticket, "
            "change_priority, or add_comment."
        )
        return "\n".join(lines)

    def _build_neutral_observation(self) -> str:
        """Expose facts without revealing the environment's recommended move."""

        lines = [
            "Jira Simulation State:",
            f"Task: {self._task_id}",
            f"Scenario seed: {self._seed}",
            f"Current step: {self._step_idx + 1}/{len(self._task_def['steps'])}",
            f"Objective: {self._task_def['description']}",
            "",
            "Tickets:",
        ]
        for ticket in sorted(self._tickets, key=lambda item: item.id):
            dependencies = self._dependencies.get(ticket.id, [])
            blocked_by = ",".join(str(ticket_id) for ticket_id in dependencies) or "none"
            lines.append(
                f"Ticket #{ticket.id}: title={ticket.title!r}; priority={ticket.priority}; "
                f"status={ticket.status}; assignee={ticket.assigned_to or 'none'}; "
                f"blocked_by={blocked_by}."
            )
        lines.extend(
            [
                "",
                "Available actions: assign_ticket, start_work, resolve_ticket, "
                "change_priority, add_comment.",
                "Choose one action and its required arguments.",
            ]
        )
        return "\n".join(lines)

    def _select_focus_ticket(self) -> Optional[Ticket]:
        """Choose the highest-priority unresolved ticket that is not blocked."""

        unresolved = [ticket for ticket in self._tickets if ticket.status != "resolved"]
        if not unresolved:
            return None

        ready = [ticket for ticket in unresolved if not self._is_blocked(ticket)]
        candidates = ready if ready else unresolved
        return sorted(candidates, key=lambda ticket: (self.PRIORITY_RANK.get(ticket.priority, 3), ticket.id))[0]

    def _build_transition_context(
        self,
        action: str,
        action_signature: str,
        requested_ticket_id: int,
        target_ticket: Optional[Ticket],
        recommended_ticket: Optional[Ticket],
    ) -> dict[str, Any]:
        """Snapshot all facts the reward function may need before mutation."""

        action_valid = action in {
            "assign_ticket",
            "start_work",
            "resolve_ticket",
            "change_priority",
            "add_comment",
        }
        blocked = self._is_blocked(target_ticket) if target_ticket else False
        unresolved_before = sum(1 for ticket in self._tickets if ticket.status != "resolved")
        return {
            "task_id": self._task_id,
            "step_idx": self._step_idx,
            "action_valid": action_valid,
            "target_exists": target_ticket is not None,
            "invalid_action": not action_valid,
            "requested_ticket_id": requested_ticket_id,
            "recommended_ticket_id": recommended_ticket.id if recommended_ticket else None,
            "selected_recommended_ticket": bool(
                target_ticket and recommended_ticket and target_ticket.id == recommended_ticket.id
            ),
            "blocked": blocked,
            "previous_action": self._action_history[-1] if self._action_history else None,
            "repeated_action": bool(self._action_history and self._action_history[-1] == action_signature),
            "priority_before": target_ticket.priority if target_ticket else None,
            "priority_after": target_ticket.priority if target_ticket else None,
            "intake_priority": target_ticket.intake_priority if target_ticket else None,
            "status_before": target_ticket.status if target_ticket else None,
            "assigned_before": bool(target_ticket.assigned_to) if target_ticket else False,
            "ready_before": bool(target_ticket and target_ticket.assigned_to and target_ticket.status == "in_progress" and not blocked),
            "unresolved_before": unresolved_before,
            "higher_priority_ready_before": self._has_higher_priority_ready_ticket(target_ticket),
            "sla_risk": self._is_sla_risk(target_ticket),
            "assigned_now": False,
            "work_started": False,
            "resolved_now": False,
            "priority_changed": False,
            "comment_added": False,
            "priority_change_first_time": False,
            "comment_first_time": False,
            "within_sla": False,
            "dependency_cleared_now": False,
            "action_success": False,
            "missing_action_parameter": None,
            "comment_useful": False,
            "priority_change_useful": False,
            "productive_action": False,
            "no_progress": False,
            "repeated_no_progress": False,
            "all_resolved_after": False,
            "episode_completed": False,
            "episode_truncated": False,
            "unresolved_after": unresolved_before,
        }

    def _finalize_transition_context(self, action: str, context: dict[str, Any]) -> None:
        # Reward shaping depends on whether the action moved the queue forward,
        # not just whether it was syntactically valid.
        unresolved_after = sum(1 for ticket in self._tickets if ticket.status != "resolved")
        context["unresolved_after"] = unresolved_after
        context["all_resolved_after"] = unresolved_after == 0
        context["episode_completed"] = context["all_resolved_after"]
        context["episode_truncated"] = unresolved_after > 0 and self._step_idx >= len(self._task_def["steps"])
        context["comment_useful"] = bool(
            context["comment_added"] and (context["blocked"] or context["sla_risk"])
        )
        context["priority_change_useful"] = bool(
            context["priority_changed"]
            and context["sla_risk"]
            and self.PRIORITY_RANK.get(context["priority_after"], 3)
            < self.PRIORITY_RANK.get(context["priority_before"], 3)
        )
        context["productive_action"] = bool(
            context["assigned_now"]
            or context["work_started"]
            or context["resolved_now"]
            or context["priority_change_useful"]
            or context["comment_useful"]
        )
        context["no_progress"] = not context["productive_action"]
        context["repeated_no_progress"] = bool(context["repeated_action"] and context["no_progress"])

    def _apply_action(
        self,
        action_data: JiraTaskAction,
        action: str,
        target_ticket: Optional[Ticket],
        context: dict[str, Any],
    ) -> None:
        """Apply a legal action effect and annotate why invalid actions failed."""

        if target_ticket is None or not context["action_valid"]:
            return

        if action == "assign_ticket":
            assignee = (action_data.assignee or "").strip()
            if not assignee:
                context["missing_action_parameter"] = "assignee"
            elif not target_ticket.assigned_to and target_ticket.status != "resolved":
                target_ticket.assigned_to = assignee
                context["assigned_now"] = True
                context["action_success"] = True
            return

        if action == "start_work":
            if (
                target_ticket.status == "open"
                and target_ticket.assigned_to
                and not context["blocked"]
            ):
                target_ticket.status = "in_progress"
                context["work_started"] = True
                context["action_success"] = True
            return

        if action == "resolve_ticket":
            if (
                target_ticket.status != "resolved"
                and target_ticket.assigned_to
                and target_ticket.status == "in_progress"
                and not context["blocked"]
            ):
                target_ticket.status = "resolved"
                resolution_comment = (action_data.comment or "").strip()
                if resolution_comment:
                    target_ticket.comments.append(resolution_comment)
                context["resolved_now"] = True
                context["within_sla"] = self._resolved_within_sla(target_ticket)
                context["dependency_cleared_now"] = self._clears_dependency(target_ticket.id)
                context["action_success"] = True
            return

        if action == "change_priority":
            new_priority = action_data.priority
            reason = (action_data.reason or "").strip()
            if new_priority is None:
                context["missing_action_parameter"] = "priority"
            elif not reason:
                context["missing_action_parameter"] = "reason"
            elif target_ticket.status != "resolved" and new_priority != target_ticket.priority:
                context["priority_change_first_time"] = target_ticket.id not in self._reprioritized_ticket_ids
                target_ticket.priority = new_priority
                context["priority_after"] = new_priority
                target_ticket.comments.append(f"Priority changed: {reason}")
                self._reprioritized_ticket_ids.add(target_ticket.id)
                context["priority_changed"] = True
                context["action_success"] = True
            return

        if action == "add_comment":
            comment = (action_data.comment or "").strip()
            if not comment:
                context["missing_action_parameter"] = "comment"
            else:
                context["comment_first_time"] = target_ticket.id not in self._commented_ticket_ids
                target_ticket.comments.append(comment)
                self._commented_ticket_ids.add(target_ticket.id)
                context["comment_added"] = True
                context["action_success"] = True

    def _is_blocked(self, ticket: Optional[Ticket]) -> bool:
        if ticket is None:
            return False
        dependencies = self._dependencies.get(ticket.id, [])
        if not dependencies:
            return False
        return any(self._ticket_status(dep_id) != "resolved" for dep_id in dependencies)

    def _ticket_status(self, ticket_id: int) -> str:
        for ticket in self._tickets:
            if ticket.id == ticket_id:
                return ticket.status
        return "resolved"

    def _all_resolved(self) -> bool:
        return all(ticket.status == "resolved" for ticket in self._tickets)

    def _has_higher_priority_ready_ticket(self, ticket: Optional[Ticket]) -> bool:
        if ticket is None:
            return False
        ticket_rank = self.PRIORITY_RANK.get(ticket.intake_priority, 3)
        for candidate in self._tickets:
            if candidate.id == ticket.id or candidate.status == "resolved" or self._is_blocked(candidate):
                continue
            if self.PRIORITY_RANK.get(candidate.intake_priority, 3) < ticket_rank:
                return True
        return False

    def _is_sla_risk(self, ticket: Optional[Ticket]) -> bool:
        if ticket is None or ticket.status == "resolved":
            return False
        threshold = self.SLA_THRESHOLDS.get(ticket.intake_priority, 5)
        age = self._step_idx - ticket.created_step
        return age >= max(1, threshold - 1)

    def _resolved_within_sla(self, ticket: Ticket) -> bool:
        threshold = self.SLA_THRESHOLDS.get(ticket.intake_priority, 5)
        age = self._step_idx - ticket.created_step
        return age <= threshold

    def _clears_dependency(self, ticket_id: int) -> bool:
        for dependency_ids in self._dependencies.values():
            if ticket_id in dependency_ids:
                return True
        return False

    @staticmethod
    def _describe_action_effect(action: str, context: dict[str, Any]) -> str:
        if not context["target_exists"]:
            return "ticket_not_found"
        if not context["action_valid"]:
            return "invalid_action"
        if context["missing_action_parameter"]:
            return f"missing_{context['missing_action_parameter']}"
        if action == "assign_ticket":
            return "ticket_assigned" if context["assigned_now"] else "assignment_no_effect"
        if action == "start_work":
            if context["work_started"]:
                return "work_started"
            if context["blocked"]:
                return "start_failed_blocked"
            if not context["assigned_before"]:
                return "start_failed_unassigned"
            return "start_no_effect"
        if action == "resolve_ticket":
            if context["resolved_now"]:
                return "ticket_resolved"
            if context["blocked"]:
                return "resolve_blocked_by_dependency"
            if not context["assigned_before"]:
                return "resolve_failed_unassigned"
            if context["status_before"] != "in_progress":
                return "resolve_failed_not_in_progress"
            return "resolve_no_effect"
        if action == "change_priority":
            return "priority_changed" if context["priority_changed"] else "priority_change_no_effect"
        if action == "add_comment":
            return "comment_added" if context["comment_added"] else "comment_no_effect"
        return "no_effect"

    @staticmethod
    def _describe_reward_reason(action: str, context: dict[str, Any]) -> str:
        if not context["target_exists"]:
            return f"ticket #{context['requested_ticket_id']} does not exist"
        if not context["action_valid"]:
            return "action name was not recognized"
        if context["missing_action_parameter"]:
            return f"{action} requires {context['missing_action_parameter']}"
        if action == "resolve_ticket" and context["blocked"]:
            return "selected ticket is blocked by unresolved dependencies"
        if action == "assign_ticket" and context["assigned_now"]:
            return f"assigned the selected {context['priority_before']} priority ticket"
        if action == "start_work" and context["work_started"]:
            return "moved the selected assigned ticket into active work"
        if action == "resolve_ticket" and context["resolved_now"]:
            if context["within_sla"]:
                return "resolved the selected ticket within SLA"
            return "resolved the selected ticket after SLA pressure increased"
        if action == "change_priority" and context["priority_changed"]:
            if context["priority_change_useful"]:
                return "reprioritized a ticket that was approaching SLA risk"
            return "changed priority without strong operational need"
        if action == "add_comment" and context["comment_added"]:
            if context["comment_useful"]:
                return "documented blocked or SLA-risk work"
            return "added a low-value operational comment"
        if context["repeated_no_progress"]:
            return "repeated a no-progress action"
        if context["no_progress"]:
            return "action did not move the queue forward"
        return "reward reflects the action outcome and current workflow state"
