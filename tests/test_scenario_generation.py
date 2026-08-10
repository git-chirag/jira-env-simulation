"""Tests that generated scenarios are reproducible, valid, and solvable."""

import unittest

from models import JiraTaskAction
from server.jira_environment import JiraTaskEnvironment
from tasks.scenarios import build_task_scenario


class ScenarioGenerationTests(unittest.TestCase):
    def test_same_task_and_seed_are_reproducible(self) -> None:
        first, first_seed = build_task_scenario("hard", seed=42)
        second, second_seed = build_task_scenario("hard", seed=42)

        self.assertEqual(first_seed, 42)
        self.assertEqual(second_seed, 42)
        self.assertEqual(first, second)

    def test_different_seeds_create_different_scenarios(self) -> None:
        first, _ = build_task_scenario("medium", seed=10)
        second, _ = build_task_scenario("medium", seed=11)

        first_identity = [(ticket["id"], ticket["title"]) for ticket in first["initial_tickets"]]
        second_identity = [(ticket["id"], ticket["title"]) for ticket in second["initial_tickets"]]
        self.assertNotEqual(first_identity, second_identity)

    def test_generated_dependencies_reference_real_tickets_without_cycles(self) -> None:
        for seed in range(20):
            scenario, _ = build_task_scenario("hard", seed=seed)
            ticket_ids = {ticket["id"] for ticket in scenario["initial_tickets"]}
            dependencies = scenario["dependencies"]

            self.assertTrue(set(dependencies).issubset(ticket_ids))
            self.assertTrue(
                all(dependency in ticket_ids for values in dependencies.values() for dependency in values)
            )

            def visit(ticket_id: int, path: set[int]) -> None:
                self.assertNotIn(ticket_id, path)
                next_path = path | {ticket_id}
                for dependency in dependencies.get(ticket_id, []):
                    visit(dependency, next_path)

            for ticket_id in ticket_ids:
                visit(ticket_id, set())

    def test_reference_policy_solves_generated_tasks(self) -> None:
        for task_id in ("easy", "medium", "hard"):
            for seed in range(10):
                env = JiraTaskEnvironment()
                env.reset(task_id=task_id, seed=seed)

                while not env.state.done:
                    focus = env._select_focus_ticket()
                    self.assertIsNotNone(focus)
                    if not focus.assigned_to:
                        action = JiraTaskAction(
                            action="assign_ticket",
                            ticket_id=focus.id,
                            assignee="agent",
                        )
                    elif focus.status != "in_progress":
                        action = JiraTaskAction(action="start_work", ticket_id=focus.id)
                    else:
                        action = JiraTaskAction(action="resolve_ticket", ticket_id=focus.id)
                    env.step(action)

                self.assertTrue(env._all_resolved(), f"{task_id=} {seed=}")


if __name__ == "__main__":
    unittest.main()
