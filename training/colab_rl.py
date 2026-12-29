"""Run the RL stages on a Colab GPU from the Colab CLI. See the README.

- ``train`` trains from SFT-v3 and keeps the best checkpoint by validation.
- ``final`` compares that checkpoint with SFT-v3 on unused journeys.
- ``all`` runs both, and stops if training found nothing better than SFT-v3.

Nothing is uploaded to Hugging Face, and no token is needed. A free session can
end at any time, so /content/rl-results.zip is rewritten after every checkpoint
and every five minutes; keep downloading it. To continue in a new session,
upload that file to the same path and run the same stage again.
"""

import subprocess
import sys
import time
import zipfile
from pathlib import Path


REPO_URL = "https://github.com/git-chirag/jira-env-simulation.git"
BRANCH = "claude/project-thread-m36wyb"
ROOT = Path("/content")
REPO = ROOT / "jira-env-simulation"
RUN = ROOT / "jirarl-rl-v4"
RESULTS = ROOT / "rl-results.zip"
STAGES = {"train": ["training.rl"], "final": ["training.evaluate_final"]}
STAGES["all"] = STAGES["train"] + STAGES["final"]


def save_results():
    """Zip the run folder, leaving out files that are still being written."""

    partial = RESULTS.with_suffix(".partial")
    with zipfile.ZipFile(partial, "w", zipfile.ZIP_DEFLATED) as archive:
        for path in sorted(RUN.rglob("*")):
            if path.is_file() and ".partial" not in str(path):
                archive.write(path, path.relative_to(ROOT))
    partial.replace(RESULTS)


def run(command, cwd=None):
    """Stream output so the CLI shows it, save results on the way, return the code."""

    print("$", *command, flush=True)
    process = subprocess.Popen(
        command, cwd=cwd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True
    )
    saved_at = time.monotonic()
    for line in process.stdout:
        print(line, end="", flush=True)
        if line.startswith("Saved checkpoint") or time.monotonic() - saved_at > 300:
            save_results()
            saved_at = time.monotonic()
    return process.wait()


def main():
    if len(sys.argv) != 2 or sys.argv[1] not in STAGES:
        sys.exit(f"Usage: colab_rl.py [{'|'.join(STAGES)}]")
    if RESULTS.exists() and not RUN.exists():
        with zipfile.ZipFile(RESULTS) as archive:
            archive.extractall(ROOT)
        print("Restored the previous session's results")
    if not REPO.exists():
        setup = ["git", "clone", "--depth", "1", "-b", BRANCH, REPO_URL, str(REPO)]
    else:
        setup = ["git", "-C", str(REPO), "pull", "--ff-only"]
    install = [sys.executable, "-m", "pip", "install", "-q"]
    install += ["-r", "requirements-training.txt", "-r", "requirements.txt"]
    code = run(setup) or run(install, cwd=REPO)
    for module in STAGES[sys.argv[1]]:
        if code:
            break
        code = run([sys.executable, "-u", "-m", module], cwd=REPO)
    save_results()
    print(f"Results: {RESULTS}")
    sys.exit(code)


if __name__ == "__main__":
    main()
