"""Run GRPO-v3 on a Colab GPU, either from the Colab CLI or inside a notebook.

    colab run --gpu T4 --keep --timeout 0 -s grpo-v3 training/colab_grpo_v3.py collect

Stages, in order:
- ``collect`` finds states the SFT model gets wrong. It does not train.
- ``train`` checks reward variation, trains, and compares with SFT on validation.
- ``evaluate`` runs the original 60 episodes and the harder suite.
- ``all`` runs the three in order, for an unattended run. It skips ``collect`` if
  its files are already there.
Each stage exits with an error if its check fails, and ``all`` stops there.
Run them in the same session, because each needs the previous one's files.
Nothing is uploaded to Hugging Face, and no token is needed.

A free session can end at any time. /content/grpo-v3-results.zip is rewritten
after every checkpoint and every five minutes, so keep downloading it. To
continue in a new session, upload that file to the same path and run the same
stage again: it restores the files and resumes. ``collect`` starts over.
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
STATES = ROOT / "jirarl-grpo-v3-states"
MODEL = ROOT / "jirarl-qwen3-0.6b-grpo-v3-canary"
RESULTS = ROOT / "grpo-v3-results.zip"
STAGES = {
    "collect": [["training.failure_states"]],
    "train": [
        ["training.grpo", "--config", "training/grpo_v3_config.json", "--no-push"],
        ["training.evaluate_grpo"],
    ],
    "evaluate": [
        ["training.evaluate_grpo", "--original-test"],
        [
            "training.evaluate_ood_rollouts",
            "--config",
            "training/ood_eval_grpo_v3_config.json",
            "--output-dir",
            str(MODEL / "ood-eval"),
        ],
    ],
}


STAGES["all"] = STAGES["collect"] + STAGES["train"] + STAGES["evaluate"]


def newest_checkpoint():
    """Return the latest fully written checkpoint; trainer_state.json comes last."""

    finished = [path.parent for path in MODEL.glob("checkpoint-*/trainer_state.json")]
    return max(finished, key=lambda path: int(path.name.split("-")[1]), default=None)


def save_results():
    """Zip states, reports, the adapter and the newest checkpoint."""

    checkpoint = newest_checkpoint()
    partial = RESULTS.with_suffix(".partial")
    with zipfile.ZipFile(partial, "w", zipfile.ZIP_DEFLATED) as archive:
        for folder in (STATES, MODEL):
            for path in sorted(folder.rglob("*")):
                parts = path.relative_to(folder).parts
                old = parts[0].startswith("checkpoint-") and folder / parts[0] != checkpoint
                if path.is_file() and not old:
                    archive.write(path, path.relative_to(ROOT))
    partial.replace(RESULTS)
    return checkpoint


def run(command, cwd=None):
    """Stream output so the CLI shows it, save each new checkpoint, return the code."""

    print("$", *command, flush=True)
    process = subprocess.Popen(
        command, cwd=cwd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True
    )
    saved, saved_at = newest_checkpoint(), time.monotonic()
    for line in process.stdout:
        print(line, end="", flush=True)
        if newest_checkpoint() != saved or time.monotonic() - saved_at > 300:
            saved, saved_at = save_results(), time.monotonic()
    return process.wait()


def main():
    if len(sys.argv) != 2 or sys.argv[1] not in STAGES:
        sys.exit(f"Usage: colab_grpo_v3.py [{'|'.join(STAGES)}]")
    if RESULTS.exists() and not STATES.exists():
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
    modules = STAGES[sys.argv[1]]
    if sys.argv[1] == "all" and (STATES / "report.json").exists():
        modules = [module for module in modules if module not in STAGES["collect"]]
    for module in modules:
        if code:
            break
        code = run([sys.executable, "-u", "-m", *module], cwd=REPO)

    save_results()
    print(f"Results: {RESULTS}")
    sys.exit(code)


if __name__ == "__main__":
    main()
