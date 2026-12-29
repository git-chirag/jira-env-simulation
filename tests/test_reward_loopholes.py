"""Regression tests: steps that advance no ticket must never raise episode return."""

import unittest

from experiment_splits import seeds_for_split
from models import JiraTaskAction
from policies import PolicyDecision, RuleBasedPolicy
from rollouts import collect_episode
from server.jira_environment import JiraTaskEnvironment
from tasks.definitions import TASK_NAMES, TASKS

EXPERT_MEAN_RETURN = 3.773667
WORK_ACTIONS = {"assign_ticket", "start_work", "resolve_ticket"}


def change_priority(ticket_id: int, priority: str) -> dict:
    return {
        "action": "change_priority",
        "ticket_id": ticket_id,
        "priority": priority,
        "reason": "Escalated before starting work.",
    }


def remaining_work(env: JiraTaskEnvironment) -> int:
    """Count the productive steps still needed to resolve every ticket."""

    return sum(
        0 if ticket.status == "resolved"
        else 1 if ticket.status == "in_progress"
        else 2 if ticket.assigned_to
        else 3
        for ticket in env._tickets
    )


def run_episode(task_id: str, seed: int, new_priority: str | None = None, before: str = ""):
    """Run the expert, optionally re-prioritizing its target before one action type.

    The change is only made when the step budget still allows full completion.
    Returns the episode return, the actions taken, and whether it completed.
    """

    env = JiraTaskEnvironment()
    observation = env.reset(task_id=task_id, seed=seed, observation_mode="neutral")
    expert = RuleBasedPolicy()
    budget = len(TASKS[task_id]["steps"])
    actions: list[dict] = []
    total = 0.0
    while not env.state.done:
        action = expert.decide(observation.text, []).action
        target = env._get_ticket(action["ticket_id"])
        has_slack = budget - env.state.step > remaining_work(env)
        if action["action"] == before and has_slack and target.priority != new_priority:
            action = change_priority(target.id, new_priority)
        observation = env.step(JiraTaskAction(**action))
        actions.append(action)
        total += observation.reward
    return total, actions, env._all_resolved()


class InvalidThenExpertPolicy(RuleBasedPolicy):
    """Emit unparseable output for the first few decisions, then act as the expert."""

    def __init__(self, invalid_steps: int) -> None:
        self.invalid_steps = invalid_steps

    def decide(self, observation, history):
        if len(history) < self.invalid_steps:
            return PolicyDecision(None, error="invalid_action_schema")
        return super().decide(observation, history)


def run_with_padding(
    task_id: str, seed: int, only_before_last_step: bool, padding_actions: tuple[str, ...]
):
    """Run the expert, spending every spare step on actions that advance no ticket.

    Work actions are aimed at an already resolved ticket so that they always fail.
    """

    env = JiraTaskEnvironment()
    observation = env.reset(task_id=task_id, seed=seed, observation_mode="neutral")
    expert = RuleBasedPolicy()
    budget = len(TASKS[task_id]["steps"])
    resolved_id = next(t.id for t in env._tickets if t.status == "resolved")
    padding = 0
    total = 0.0
    while not env.state.done:
        action = expert.decide(observation.text, []).action
        work_left = remaining_work(env)
        has_slack = budget - env.state.step > work_left
        if has_slack and (work_left == 1 or not only_before_last_step):
            action = {
                "action": padding_actions[padding % len(padding_actions)],
                "ticket_id": resolved_id,
                "assignee": "agent",
                "comment": "Still working on this.",
            }
            padding += 1
        observation = env.step(JiraTaskAction(**action))
        total += observation.reward
    return total, padding, env._all_resolved()


def replay(task_id: str, seed: int, actions: list[dict]) -> float:
    env = JiraTaskEnvironment()
    env.reset(task_id=task_id, seed=seed, observation_mode="neutral")
    return sum(env.step(JiraTaskAction(**action)).reward for action in actions)


class PriorityRewardLoopholeTests(unittest.TestCase):
    def setUp(self) -> None:
        self.cases = [
            (task_id, seed) for task_id in TASK_NAMES for seed in seeds_for_split("test", 20)
        ]

    def test_expert_return_baseline(self) -> None:
        runs = [run_episode(task_id, seed) for task_id, seed in self.cases]

        self.assertTrue(all(completed for _, _, completed in runs))
        self.assertAlmostEqual(
            sum(total for total, _, _ in runs) / len(runs), EXPERT_MEAN_RETURN, places=6
        )

    def test_reprioritizing_does_not_beat_expert(self) -> None:
        expert_mean = sum(run_episode(*case)[0] for case in self.cases) / len(self.cases)

        for new_priority in ("high", "medium", "low"):
            for before in sorted(WORK_ACTIONS):
                with self.subTest(new_priority=new_priority, before=before):
                    runs = [run_episode(*case, new_priority, before) for case in self.cases]
                    self.assertTrue(all(completed for _, _, completed in runs))
                    self.assertTrue(
                        any(a["action"] == "change_priority" for _, acts, _ in runs for a in acts)
                    )
                    mean = sum(total for total, _, _ in runs) / len(runs)
                    self.assertLessEqual(mean, expert_mean + 1e-9)

    def test_removing_priority_changes_never_lowers_return(self) -> None:
        for case in self.cases:
            for new_priority in ("high", "medium", "low"):
                for before in sorted(WORK_ACTIONS):
                    with self.subTest(case=case, new_priority=new_priority, before=before):
                        total, actions, _ = run_episode(*case, new_priority, before)
                        work_only = [a for a in actions if a["action"] in WORK_ACTIONS]
                        self.assertLessEqual(total, replay(*case, work_only) + 1e-9)

    def test_lowering_priority_does_not_extend_sla(self) -> None:
        env = JiraTaskEnvironment()
        env.reset(task_id="medium", seed=2000)
        ticket = next(t for t in env._tickets if t.status == "in_progress")
        env.step(JiraTaskAction(**change_priority(ticket.id, "low")))
        env._step_idx = env.SLA_THRESHOLDS["medium"]
        self.assertEqual(ticket.priority, "low")
        self.assertTrue(env._resolved_within_sla(ticket))

        env._step_idx += 1
        self.assertFalse(env._resolved_within_sla(ticket))

    def test_priority_change_reward_is_clawed_back(self) -> None:
        env = JiraTaskEnvironment()
        env.reset(task_id="easy", seed=2000)
        ticket = next(t for t in env._tickets if t.status == "open")
        changed = env.step(JiraTaskAction(**change_priority(ticket.id, "medium")))
        assigned = env.step(
            JiraTaskAction(action="assign_ticket", ticket_id=ticket.id, assignee="agent")
        )

        self.assertGreater(changed.reward, 0)
        self.assertEqual(assigned.metadata["idle_step_clawback"], changed.reward)

    def assert_padding_does_not_beat_expert(self, *padding_actions: str) -> None:
        for only_before_last_step in (True, False):
            for case in self.cases:
                with self.subTest(case=case, only_before_last_step=only_before_last_step):
                    expert_total, _, _ = run_episode(*case)
                    total, padding, completed = run_with_padding(
                        *case, only_before_last_step, padding_actions
                    )
                    self.assertGreater(padding, 0)
                    self.assertTrue(completed)
                    self.assertLessEqual(total, expert_total + 1e-9)

    def test_comment_padding_does_not_beat_expert(self) -> None:
        self.assert_padding_does_not_beat_expert("add_comment")

    def test_failed_action_padding_does_not_beat_expert(self) -> None:
        for action in sorted(WORK_ACTIONS):
            self.assert_padding_does_not_beat_expert(action)
        self.assert_padding_does_not_beat_expert("assign_ticket", "start_work")

    def test_invalid_output_padding_does_not_beat_expert(self) -> None:
        for task_id, seed in self.cases:
            with self.subTest(case=(task_id, seed)):
                expert = collect_episode(RuleBasedPolicy(), task_id, seed, "neutral")
                spare_steps = len(TASKS[task_id]["steps"]) - len(expert.steps)
                padded = collect_episode(InvalidThenExpertPolicy(spare_steps), task_id, seed, "neutral")
                self.assertEqual(padded.invalid_actions, spare_steps)
                self.assertTrue(padded.completed)
                self.assertLessEqual(padded.total_reward, expert.total_reward + 1e-9)

    def test_comment_reward_is_clawed_back(self) -> None:
        env = JiraTaskEnvironment()
        env.reset(task_id="easy", seed=2000)
        ticket = next(t for t in env._tickets if t.status == "open")
        commented = env.step(
            JiraTaskAction(action="add_comment", ticket_id=ticket.id, comment="Noted.")
        )
        assigned = env.step(
            JiraTaskAction(action="assign_ticket", ticket_id=ticket.id, assignee="agent")
        )

        self.assertGreater(commented.reward, 0)
        self.assertEqual(assigned.metadata["idle_step_clawback"], commented.reward)


if __name__ == "__main__":
    unittest.main()
