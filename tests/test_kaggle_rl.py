"""Check the Kaggle session's packaging, time limit, and hand-over."""

import json
import subprocess
import sys
import tempfile
import time
import unittest
from pathlib import Path
from unittest import mock

from training import kaggle_rl
from training.prepare_kaggle import prepare
from training.rl import load_config


class KaggleTests(unittest.TestCase):
    def setUp(self) -> None:
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)

    def test_each_session_is_private_and_attaches_the_one_before(self) -> None:
        sources = []
        for session in (1, 2):
            config = Path(kaggle_rl.__file__).parent / "rl_v5_config.json"
            folder = prepare("someone", session, self.root, config, "abc123")
            script = (folder / "kaggle_rl.py").read_text(encoding="utf-8")
            compile(script, "kaggle_rl.py", "exec")
            for line in (
                'COMMIT = "abc123"', 'CONFIG = "training/rl_v5_config.json"',
                'RUN = Path("/content/jirarl-rl-v5")',
            ):
                self.assertIn(line + "\n", script)
            metadata = json.loads((folder / "kernel-metadata.json").read_text(encoding="utf-8"))
            self.assertTrue(metadata["is_private"])
            self.assertEqual(metadata["id"], f"someone/{metadata['title'].lower().replace(' ', '-')}")
            self.assertEqual(metadata["machine_shape"], "NvidiaTeslaT4")
            self.assertTrue((folder / metadata["code_file"]).exists())
            sources.append(metadata["kernel_sources"])
        self.assertEqual(sources, [[], ["someone/jirarl-rl-v5-1"]])

    def test_run_folder_matches_the_settings(self) -> None:
        config = load_config(Path(kaggle_rl.__file__).parent / "rl_config.json")
        self.assertEqual(str(kaggle_rl.RUN), config["output_dir"])

    def test_next_session_copies_the_furthest_run(self) -> None:
        for name, update in (("a", 25), ("b/c", 50)):
            last = self.root / "input" / name / "jirarl-rl-v4" / "last"
            last.mkdir(parents=True)
            (last / "state.json").write_text(json.dumps({"update": update}), encoding="utf-8")
            rows = "".join(json.dumps({"update": n}) + "\n" for n in range(1, update + 4))
            (last.parent / "updates.jsonl").write_text(rows + '{"upd', encoding="utf-8")
        saved = self.root / "saved"
        self.assertTrue(kaggle_rl.restore(self.root / "input", saved))
        self.assertEqual(json.loads((saved / "last/state.json").read_text())["update"], 50)
        self.assertEqual(len((saved / "updates.jsonl").read_text().splitlines()), 50)
        self.assertFalse(kaggle_rl.restore(self.root / "missing", self.root / "other"))

    def test_command_stops_when_the_session_time_is_used(self) -> None:
        started = time.monotonic()
        code = kaggle_rl.run([sys.executable, "-c", "import time; time.sleep(30)"], started + 0.5)
        self.assertIsNone(code)
        self.assertLess(time.monotonic() - started, 10)
        self.assertEqual(kaggle_rl.run([sys.executable, "-c", "exit(2)"], started + 30), 2)

    def test_final_test_runs_only_after_successful_training(self) -> None:
        for codes, words in (
            ([0, 0], "finished: RL beat"), ([2], "finished: training found no"),
            ([0, 2], "finished: final test found no"), ([None], "unfinished"),
            ([0, None], "unfinished"), ([1], "failed"),
        ):
            with self.subTest(codes=codes), mock.patch.object(kaggle_rl, "run", side_effect=codes) as run:
                self.assertTrue(kaggle_rl.run_stages(0.0).startswith(words))
                self.assertEqual(run.call_count, len(codes))

    def test_a_session_without_a_t4_or_internet_stops_at_once(self) -> None:
        for gpus, reached, words in (("", None, "no T4"), ("GPU 0: Tesla T4", OSError("off"), "Internet")):
            answer = subprocess.CompletedProcess([], 0, stdout=gpus)
            with mock.patch.object(subprocess, "run", return_value=answer), mock.patch.object(
                kaggle_rl.urllib.request, "urlopen", side_effect=reached
            ), mock.patch.dict("os.environ"), self.assertRaisesRegex(SystemExit, words):
                kaggle_rl.main()


if __name__ == "__main__":
    unittest.main()
