import unittest

from inference import build_action_payload, normalize_action
from models import JiraStepRequest, JiraTaskAction
from server.jira_environment import JiraTaskEnvironment


class StructuredActionTests(unittest.TestCase):
    def setUp(self) -> None:
        self.env = JiraTaskEnvironment()
        self.env.reset(task_id="medium")

    def ticket(self, ticket_id: int):
        return next(ticket for ticket in self.env._tickets if ticket.id == ticket_id)

    def test_nested_request_preserves_action_fields(self) -> None:
        request = JiraStepRequest(
            action={
                "action": "assign_ticket",
                "ticket_id": 5,
                "assignee": "cleanup-team",
            }
        )

        self.assertEqual(request.action.ticket_id, 5)
        self.assertEqual(request.action.assignee, "cleanup-team")

    def test_baseline_parses_and_builds_structured_actions(self) -> None:
        parsed = normalize_action(
            '{"action":"start_work","ticket_id":3}'
        )
        assigned = build_action_payload("assign_ticket", 3)

        self.assertEqual(parsed, {"action": "start_work", "ticket_id": 3})
        self.assertEqual(
            assigned,
            {"action": "assign_ticket", "ticket_id": 3, "assignee": "agent"},
        )

    def test_agent_selected_ticket_is_the_action_target(self) -> None:
        result = self.env.step(
            JiraTaskAction(
                action="assign_ticket",
                ticket_id=5,
                assignee="cleanup-team",
            )
        )

        self.assertIsNone(self.ticket(1).assigned_to)
        self.assertEqual(self.ticket(5).assigned_to, "cleanup-team")
        self.assertEqual(result.metadata["focus_ticket_id"], 1)
        self.assertEqual(result.metadata["target_ticket_id"], 5)
        self.assertFalse(result.metadata["selected_recommended_ticket"])

    def test_start_work_controls_status_transition(self) -> None:
        failed = self.env.step(JiraTaskAction(action="start_work", ticket_id=1))
        self.assertEqual(self.ticket(1).status, "open")
        self.assertEqual(failed.metadata["action_effect"], "start_failed_unassigned")

        self.env.step(
            JiraTaskAction(action="assign_ticket", ticket_id=1, assignee="payments-team")
        )
        started = self.env.step(JiraTaskAction(action="start_work", ticket_id=1))

        self.assertEqual(self.ticket(1).status, "in_progress")
        self.assertEqual(started.metadata["action_effect"], "work_started")

    def test_priority_and_reason_are_supplied_by_agent(self) -> None:
        result = self.env.step(
            JiraTaskAction(
                action="change_priority",
                ticket_id=5,
                priority="high",
                reason="Cleanup is now blocking the release.",
            )
        )

        self.assertEqual(self.ticket(5).priority, "high")
        self.assertIn("blocking the release", self.ticket(5).comments[-1])
        self.assertEqual(result.metadata["action_effect"], "priority_changed")

    def test_comment_text_is_supplied_by_agent(self) -> None:
        comment = "Waiting for evidence from the payment provider."
        result = self.env.step(
            JiraTaskAction(action="add_comment", ticket_id=2, comment=comment)
        )

        self.assertEqual(self.ticket(2).comments[-1], comment)
        self.assertEqual(result.metadata["action_effect"], "comment_added")

    def test_missing_action_parameter_returns_training_feedback(self) -> None:
        result = self.env.step(JiraTaskAction(action="assign_ticket", ticket_id=1))

        self.assertEqual(result.reward, 0.01)
        self.assertEqual(result.metadata["action_effect"], "missing_assignee")
        self.assertIn("requires assignee", result.metadata["reward_reason"])

    def test_unknown_ticket_does_not_fall_back_to_focus(self) -> None:
        result = self.env.step(
            JiraTaskAction(action="assign_ticket", ticket_id=999, assignee="agent")
        )

        self.assertEqual(result.reward, 0.01)
        self.assertEqual(result.metadata["action_effect"], "ticket_not_found")
        self.assertIsNone(self.ticket(1).assigned_to)

    def test_blocked_ticket_cannot_be_resolved(self) -> None:
        self.env.reset(task_id="hard")
        result = self.env.step(JiraTaskAction(action="resolve_ticket", ticket_id=2))

        self.assertEqual(self.ticket(2).status, "in_progress")
        self.assertEqual(result.reward, 0.01)
        self.assertEqual(result.metadata["action_effect"], "resolve_blocked_by_dependency")


if __name__ == "__main__":
    unittest.main()
