"""Integration test proving OpenEnv WebSockets use the authoritative state machine."""

import re
import unittest

from fastapi.testclient import TestClient

from server.app import app


class OpenEnvClientRouteTests(unittest.TestCase):
    def test_websocket_client_route_uses_the_authoritative_environment(self) -> None:
        client = TestClient(app)

        with client.websocket_connect("/ws") as websocket:
            websocket.send_json(
                {"type": "reset", "data": {"task_id": "easy", "seed": 9, "observation_mode": "guided"}}
            )
            reset = websocket.receive_json()
            observation = reset["data"]["observation"]
            focus_match = re.search(
                r"Recommended focus: Ticket #(\d+)", observation["text"]
            )
            self.assertIsNotNone(focus_match)
            focus_id = int(focus_match.group(1))

            websocket.send_json(
                {
                    "type": "step",
                    "data": {
                        "action": "assign_ticket",
                        "ticket_id": focus_id,
                        "assignee": "agent",
                    },
                }
            )
            step = websocket.receive_json()

            self.assertEqual(reset["type"], "observation")
            self.assertEqual(observation["task_id"], "easy")
            self.assertIn(f"Recommended focus: Ticket #{focus_id}", observation["text"])
            self.assertNotIn('Example: {"action":', observation["text"])
            self.assertEqual(step["type"], "observation")
            self.assertEqual(step["data"]["reward"], 0.44)
            self.assertIn("assigned to agent", step["data"]["observation"]["text"])


if __name__ == "__main__":
    unittest.main()
