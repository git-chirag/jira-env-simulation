"""Train and then run the final test, unattended, on Kaggle's free T4 GPUs.

``training/prepare_kaggle.py`` packages this file as a private kernel. It uses
the same settings and stages as the Colab run, and needs no token.

Kaggle stops a session after 12 hours and may drop its files, so this script
stops itself after 11. Files are only available once the session has ended.
A later session copies the previous session's output and continues from it.
"""

import json
import os
import shutil
import subprocess
import sys
import time
import urllib.request
from pathlib import Path


REPO_URL = "https://github.com/git-chirag/jira-env-simulation.git"
# prepare_kaggle.py fills in the next three. Every session runs this exact
# version, whatever is pushed later.
COMMIT = ""
CONFIG = "training/rl_config.json"
# The settings file names this folder. Linking it keeps the settings unchanged.
RUN = Path("/content/jirarl-rl-v4")
REPO = Path("/tmp/jira-env-simulation")
INPUT = Path("/kaggle/input")
OUTPUT = Path("/kaggle/working")
SESSION_SECONDS = 11 * 3600
# Exit code of both stages when RL did not beat SFT-v3.
NOT_BETTER = 2


def restore(source, saved):
    """Copy the furthest run found in an attached session's output, if any."""

    states = [
        path for name in ("last", "last.partial") for path in source.rglob(f"{name}/state.json")
    ]
    if not states or saved.exists():
        return False
    update, furthest = max((json.loads(path.read_text())["update"], path) for path in states)
    shutil.copytree(furthest.parent.parent, saved)
    # Drop log rows for updates that were cut off and will now be repeated.
    log = saved / "updates.jsonl"
    if log.exists():
        rows = [line for line in log.read_text().splitlines() if line.endswith("}")]
        log.write_text("".join(f"{row}\n" for row in rows if json.loads(row)["update"] <= update))
    return True


def saving(folder):
    """True between saving a new best policy and the checkpoint that records it."""

    best, state = folder / "best", folder / "last" / "state.json"
    return best.exists() and (
        not state.exists() or best.stat().st_mtime > state.stat().st_mtime
    )


def run(command, deadline, cwd=None):
    """Return the exit code, or None if the session's time ran out first."""

    print("$", *command, flush=True)
    process = subprocess.Popen(command, cwd=cwd)
    try:
        return process.wait(timeout=max(0.0, deadline - time.monotonic()))
    except subprocess.TimeoutExpired:
        for _ in range(60):
            if not saving(RUN):
                break
            time.sleep(1)
        process.kill()
        process.wait()
        return None


def run_stages(deadline):
    """Train, then test the kept checkpoint. Return what happened."""

    for name, module in (("training", "training.rl"), ("final test", "training.evaluate_final")):
        code = run([sys.executable, "-u", "-m", module, "--config", CONFIG], deadline, REPO)
        if code is None:
            return f"unfinished: time ran out during {name}; start the next session"
        if code == NOT_BETTER:
            return f"finished: {name} found no improvement over SFT-v3"
        if code:
            return f"failed: {name} exited with code {code}; see the log"
    return "finished: RL beat SFT-v3 on the final test"


def main():
    deadline = time.monotonic() + SESSION_SECONDS
    gpus = subprocess.run(["nvidia-smi", "-L"], capture_output=True, text=True, check=False).stdout
    print(gpus or "No GPU found", flush=True)
    if "T4" not in gpus:
        sys.exit(
            "SETUP FAILED: no T4 GPU in this session. Push with --accelerator NvidiaTeslaT4, "
            "and check that the account's phone number is verified and GPU quota is left."
        )
    for site in ("https://github.com", "https://huggingface.co", "https://pypi.org"):
        try:
            urllib.request.urlopen(site, timeout=30).close()
        except OSError as error:
            sys.exit(
                f"SETUP FAILED: cannot reach {site} ({error}). Internet must be on for this "
                "notebook, which needs a phone-verified account."
            )
    # The run is written for one GPU. Without this the model could be split over both.
    os.environ["CUDA_VISIBLE_DEVICES"] = "0"
    os.environ["USE_TF"] = "0"

    saved = OUTPUT / RUN.name
    print("Continuing the previous session" if restore(INPUT, saved) else "Starting a new run")
    saved.mkdir(parents=True, exist_ok=True)
    RUN.parent.mkdir(parents=True, exist_ok=True)
    RUN.symlink_to(saved, target_is_directory=True)

    pip = [sys.executable, "-m", "pip"]
    for command, folder in (
        (["git", "clone", "-q", "--no-checkout", REPO_URL, str(REPO)], None),
        (["git", "checkout", "-q", "--detach", COMMIT], REPO),
        ([*pip, "install", "-q", "-r", "requirements-training.txt", "-r", "requirements.txt"], REPO),
        # Unused here, and PEFT refuses to load beside some versions of it.
        ([*pip, "uninstall", "-q", "-y", "torchao"], None),
    ):
        if run(command, deadline, folder) != 0:
            sys.exit(f"SETUP FAILED: {' '.join(command)}")

    outcome = run_stages(deadline)
    (saved / "outcome.txt").write_text(outcome + "\n", encoding="utf-8")
    print(f"OUTCOME {outcome}", flush=True)
    # Kaggle marks a non-zero exit as failed, and its files might then not attach
    # to the next session. Fail only when there is no progress to keep.
    if outcome.startswith("failed") and not (saved / "last").exists():
        sys.exit(1)


if __name__ == "__main__":
    main()
