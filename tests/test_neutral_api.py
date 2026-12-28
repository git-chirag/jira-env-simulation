"""Prove the public API never leaks the recommended move in neutral mode."""

import unittest
from unittest.mock import patch

from fastapi.testclient import TestClient

import inference
from policies import RuleBasedPolicy
from server.app import app
from server.episode_store import HINT_METADATA_KEYS
from tasks.definitions import TASKS


HINT_PHRASES = (
    "recommended",
    "focus",
    "best next move",
    "next move should",
    "most urgent",
    "ready to close",
    "ready to resolve",
    "needs active work",
    "before trying to close",
)
RESET_ROUTES = ("/reset", "/episodes")


class NeutralApiTests(unittest.TestCase):
    def setUp(self) -> None:
        self.client = TestClient(app)

    def reset(self, route: str, **payload) -> dict:
        response = self.client.post(route, json=payload)
        self.assertIn(response.status_code, (200, 201), response.text)
        body = response.json()
        self.addCleanup(self.client.delete, f"/episodes/{body['episode_id']}")
        return body

    def step(self, route: str, episode_id: str, action: dict) -> dict:
        if route == "/reset":
            response = self.client.post(
                "/step", json={"episode_id": episode_id, "action": action}
            )
        else:
            response = self.client.post(
                f"/episodes/{episode_id}/steps", json={"action": action}
            )
        self.assertEqual(response.status_code, 200, response.text)
        return response.json()

    def assert_no_hints(self, body: dict) -> None:
        text = body["observation"]["text"].lower()
        for phrase in HINT_PHRASES:
            self.assertNotIn(phrase, text)
        self.assertFalse(HINT_METADATA_KEYS & set(body["info"]))

    def test_full_neutral_episodes_contain_no_hints(self) -> None:
        for route in RESET_ROUTES:
            for mode in ({}, {"observation_mode": "neutral"}):
                for task_id in TASKS:
                    with self.subTest(route=route, mode=mode, task_id=task_id):
                        body = self.reset(route, task_id=task_id, seed=303, **mode)
                        self.assert_no_hints(body)
                        # A failed action leaves the recommendation unchanged, so
                        # leaked metadata here would reveal the next answer.
                        body = self.step(
                            route,
                            body["episode_id"],
                            {"action": "start_work", "ticket_id": 9999},
                        )
                        self.assert_no_hints(body)
                        while not body["done"]:
                            action = RuleBasedPolicy().decide(
                                body["observation"]["text"], []
                            ).action
                            body = self.step(route, body["episode_id"], action)
                            self.assert_no_hints(body)

    def test_guided_mode_is_honored_when_requested(self) -> None:
        for route in RESET_ROUTES:
            with self.subTest(route=route):
                body = self.reset(
                    route, task_id="hard", seed=303, observation_mode="guided"
                )
                self.assertIn("Recommended focus:", body["observation"]["text"])
                body = self.step(
                    route,
                    body["episode_id"],
                    {"action": "start_work", "ticket_id": 9999},
                )
                self.assertIn("Recommended focus:", body["observation"]["text"])
                self.assertTrue(HINT_METADATA_KEYS <= set(body["info"]))

    def test_unknown_mode_is_rejected(self) -> None:
        for route in RESET_ROUTES:
            response = self.client.post(route, json={"observation_mode": "hinted"})
            self.assertEqual(response.status_code, 422)

    def test_websocket_defaults_to_neutral(self) -> None:
        with self.client.websocket_connect("/ws") as websocket:
            websocket.send_json({"type": "reset", "data": {"task_id": "hard", "seed": 303}})
            reset = websocket.receive_json()
            websocket.send_json(
                {"type": "step", "data": {"action": "start_work", "ticket_id": 9999}}
            )
            step = websocket.receive_json()
        for message in (reset, step):
            serialized = str(message).lower()
            for phrase in (*HINT_PHRASES, *HINT_METADATA_KEYS):
                self.assertNotIn(phrase, serialized)

    def test_inference_requests_neutral_observations(self) -> None:
        with patch.object(inference, "_post_env_json", return_value={}) as post:
            inference.reset_env("easy", 101)
        self.assertEqual(post.call_args.args[1]["observation_mode"], "neutral")


if __name__ == "__main__":
    unittest.main()
