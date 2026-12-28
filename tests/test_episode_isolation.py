"""Concurrency and lifecycle tests for independently addressed REST episodes."""

import unittest
from concurrent.futures import ThreadPoolExecutor
import re

from fastapi.testclient import TestClient

from models import JiraTaskAction
from server.app import app
from server.episode_store import EpisodeNotFoundError, EpisodeStore


class EpisodeIsolationTests(unittest.TestCase):
    def setUp(self) -> None:
        self.client = TestClient(app)
        self.episode_ids: list[str] = []

    def tearDown(self) -> None:
        # Explicit cleanup keeps the module-level API store from leaking test state.
        for episode_id in self.episode_ids:
            self.client.delete(f"/episodes/{episode_id}")

    def create_episode(self, task_id: str) -> tuple[str, dict]:
        response = self.client.post("/episodes", json={"task_id": task_id, "observation_mode": "guided"})
        self.assertEqual(response.status_code, 201)
        payload = response.json()
        self.episode_ids.append(payload["episode_id"])
        return payload["episode_id"], payload

    def step(self, episode_id: str, action: dict) -> dict:
        response = self.client.post(
            f"/episodes/{episode_id}/steps",
            json={"action": action},
        )
        self.assertEqual(response.status_code, 200)
        return response.json()

    @staticmethod
    def focus_ticket_id(payload: dict) -> int:
        match = re.search(
            r"Recommended focus: Ticket #(\d+)",
            payload["observation"]["text"],
        )
        if match is None:
            raise AssertionError("Observation did not include a recommended focus ticket")
        return int(match.group(1))

    def test_interleaved_agents_keep_independent_state(self) -> None:
        easy_id, easy_reset = self.create_episode("easy")
        hard_id, hard_reset = self.create_episode("hard")

        self.assertNotEqual(easy_id, hard_id)
        self.assertEqual(easy_reset["observation"]["task_id"], "easy")
        self.assertEqual(hard_reset["observation"]["task_id"], "hard")

        for episode_id, reset_payload in ((easy_id, easy_reset), (hard_id, hard_reset)):
            focus_id = self.focus_ticket_id(reset_payload)
            assigned = self.step(
                episode_id,
                {
                    "action": "assign_ticket",
                    "ticket_id": focus_id,
                    "assignee": "agent",
                },
            )
            self.assertEqual(assigned["info"]["action_effect"], "ticket_assigned")
            started = self.step(
                episode_id,
                {"action": "start_work", "ticket_id": focus_id},
            )
            self.assertEqual(started["info"]["action_effect"], "work_started")

        easy_focus_id = self.focus_ticket_id(easy_reset)
        hard_focus_id = self.focus_ticket_id(hard_reset)
        easy_result = self.step(
            easy_id,
            {"action": "resolve_ticket", "ticket_id": easy_focus_id},
        )
        hard_result = self.step(
            hard_id,
            {"action": "resolve_ticket", "ticket_id": hard_focus_id},
        )

        self.assertTrue(easy_result["done"])
        self.assertFalse(hard_result["done"])

        easy_state = self.client.get(f"/episodes/{easy_id}").json()
        hard_state = self.client.get(f"/episodes/{hard_id}").json()
        self.assertEqual(easy_state["task_id"], "easy")
        self.assertEqual(hard_state["task_id"], "hard")
        self.assertTrue(easy_state["done"])
        self.assertFalse(hard_state["done"])

    def test_openenv_aliases_require_and_return_episode_id(self) -> None:
        reset_response = self.client.post("/reset", json={"task_id": "easy", "seed": 77, "observation_mode": "guided"})
        self.assertEqual(reset_response.status_code, 200)
        self.assertEqual(reset_response.json()["seed"], 77)
        episode_id = reset_response.json()["episode_id"]
        focus_id = self.focus_ticket_id(reset_response.json())
        self.episode_ids.append(episode_id)

        step_response = self.client.post(
            "/step",
            json={
                "episode_id": episode_id,
                "action": {
                    "action": "assign_ticket",
                    "ticket_id": focus_id,
                    "assignee": "agent",
                },
            },
        )
        self.assertEqual(step_response.status_code, 200)
        self.assertEqual(step_response.json()["episode_id"], episode_id)

        state_response = self.client.get("/state", params={"episode_id": episode_id})
        self.assertEqual(state_response.status_code, 200)
        self.assertEqual(state_response.json()["episode_id"], episode_id)
        self.assertEqual(state_response.json()["seed"], 77)

    def test_unknown_episode_returns_not_found(self) -> None:
        response = self.client.get("/episodes/not-a-real-episode")
        self.assertEqual(response.status_code, 404)

    def test_parallel_episode_creation_and_steps_are_isolated(self) -> None:
        store = EpisodeStore()

        def create_and_assign(index: int) -> tuple[str, str, int]:
            task_id = "easy" if index % 2 == 0 else "hard"
            episode_id, observation = store.create(task_id, observation_mode="guided")
            match = re.search(r"Recommended focus: Ticket #(\d+)", observation.text)
            if match is None:
                raise AssertionError("Missing focus ticket")
            store.step(
                episode_id,
                JiraTaskAction(
                    action="assign_ticket",
                    ticket_id=int(match.group(1)),
                    assignee=f"agent-{index}",
                ),
            )
            state = store.state(episode_id)
            return episode_id, state.task_id, state.step

        with ThreadPoolExecutor(max_workers=8) as executor:
            results = list(executor.map(create_and_assign, range(20)))

        self.assertEqual(len({result[0] for result in results}), 20)
        self.assertTrue(all(result[2] == 1 for result in results))
        self.assertEqual(sum(result[1] == "easy" for result in results), 10)
        self.assertEqual(sum(result[1] == "hard" for result in results), 10)

    def test_expired_episode_is_removed(self) -> None:
        store = EpisodeStore(ttl_seconds=0)
        episode_id, _ = store.create("easy")

        with self.assertRaises(EpisodeNotFoundError):
            store.state(episode_id)


if __name__ == "__main__":
    unittest.main()
