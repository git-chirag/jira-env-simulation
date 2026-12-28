"""Check that a Colab session's results survive into a new session."""

import json
import tempfile
import unittest
import zipfile
from pathlib import Path
from unittest import mock

from training import colab_grpo_v3 as colab


class ColabResumeTests(unittest.TestCase):
    def test_results_keep_states_and_only_the_newest_finished_checkpoint(self) -> None:
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            states, model = root / "states", root / "model"
            for path in (
                states / "states.jsonl",
                model / "checkpoint-5" / "trainer_state.json",
                model / "checkpoint-10" / "trainer_state.json",
                model / "checkpoint-10" / "optimizer.pt",
                model / "checkpoint-15" / "optimizer.pt",
            ):
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_text(json.dumps({}), encoding="utf-8")
            with mock.patch.multiple(
                colab, ROOT=root, STATES=states, MODEL=model, RESULTS=root / "results.zip"
            ):
                self.assertEqual(colab.save_results(), model / "checkpoint-10")
            with zipfile.ZipFile(root / "results.zip") as archive:
                names = set(archive.namelist())
        self.assertEqual(
            names,
            {
                "states/states.jsonl",
                "model/checkpoint-10/trainer_state.json",
                "model/checkpoint-10/optimizer.pt",
            },
        )


if __name__ == "__main__":
    unittest.main()
