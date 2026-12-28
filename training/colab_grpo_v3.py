"""Run GRPO-v3 on a Colab GPU, either from the Colab CLI or inside a notebook.

    colab run --gpu T4 --keep --timeout 0 -s grpo-v3 training/colab_grpo_v3.py collect

Stages: ``collect`` finds states the SFT model gets wrong and does not train.
``train`` checks reward variation, trains, and compares with SFT. Run them in
the same session, because ``train`` needs the files ``collect`` wrote. Nothing
is uploaded to Hugging Face. Results are zipped to /content/grpo-v3-results.zip.
"""

import subprocess
import sys
import zipfile
from pathlib import Path


REPO_URL = "https://github.com/git-chirag/jira-env-simulation.git"
BRANCH = "claude/project-thread-m36wyb"
REPO = Path("/content/jira-env-simulation")
STATES = Path("/content/jirarl-grpo-v3-states")
MODEL = Path("/content/jirarl-qwen3-0.6b-grpo-v3-canary")
RESULTS = Path("/content/grpo-v3-results.zip")
STAGES = {
    "collect": [["training.failure_states"]],
    "train": [
        ["training.grpo", "--config", "training/grpo_v3_config.json", "--no-push"],
        ["training.evaluate_recovery"],
    ],
}


def run(command, cwd=None):
    """Stream output through this process so the CLI shows it, and return the code."""

    print("$", *command, flush=True)
    process = subprocess.Popen(
        command, cwd=cwd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True
    )
    for line in process.stdout:
        print(line, end="", flush=True)
    return process.wait()


def main():
    if len(sys.argv) != 2 or sys.argv[1] not in STAGES:
        sys.exit(f"Usage: colab_grpo_v3.py [{'|'.join(STAGES)}]")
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
        code = run([sys.executable, "-u", "-m", *module], cwd=REPO)

    with zipfile.ZipFile(RESULTS, "w", zipfile.ZIP_DEFLATED) as archive:
        for folder in (STATES, MODEL):
            for path in folder.rglob("*"):
                if path.is_file() and "checkpoint-" not in str(path):
                    archive.write(path, path.relative_to("/content"))
    print(f"Results: {RESULTS}")
    sys.exit(code)


if __name__ == "__main__":
    main()
