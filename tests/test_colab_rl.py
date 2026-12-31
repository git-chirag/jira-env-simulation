"""Check that a Colab session's results survive into a new session."""

import tempfile
import unittest
import zipfile
from pathlib import Path
from unittest import mock

from training import colab_rl


class ColabResumeTests(unittest.TestCase):
    def test_results_hold_finished_files_only(self) -> None:
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            for name in ("last/state.json", "best/a.safetensors", "last.partial/state.json",
                         "final/sft_original.partial", "updates.jsonl"):
                path = root / "run" / name
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_text("{}", encoding="utf-8")
            with mock.patch.multiple(
                colab_rl, ROOT=root, RUN=root / "run", RESULTS=root / "results.zip"
            ):
                colab_rl.save_results()
            with zipfile.ZipFile(root / "results.zip") as archive:
                names = set(archive.namelist())
        self.assertEqual(
            names, {"run/last/state.json", "run/best/a.safetensors", "run/updates.jsonl"}
        )


if __name__ == "__main__":
    unittest.main()
