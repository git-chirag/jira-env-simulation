"""Train SFT-v3 on a Colab GPU, continuing an earlier run if one was cut short.

Run it from a Mac with the Colab CLI; see reports/varied_v3/README.md. Every
50 steps a full checkpoint goes to the Hugging Face model repository, so after
a lost session the same commands in a new one pick up from there.
"""

import os
import subprocess
from pathlib import Path

REPOSITORY = "https://github.com/git-chirag/jira-env-simulation.git"
BRANCH = "claude/project-thread-rr1hyy"
CHECKOUT = Path("/content/jira-env-simulation")
TOKEN_FILE = Path("/content/hf_token")


def run(*command: str, **options) -> None:
    print("$", " ".join(command), flush=True)
    # Stream the child's output so a failure shows its real traceback.
    with subprocess.Popen(
        command, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, **options
    ) as process:
        for line in process.stdout:
            print(line, end="", flush=True)
    if process.returncode:
        raise SystemExit(f"Failed with exit code {process.returncode}: {command[0]}")


def main() -> None:
    if not TOKEN_FILE.is_file():
        raise SystemExit(f"Upload a write-capable Hugging Face token to {TOKEN_FILE} first")
    # Passed through the environment only, so the token never reaches the log.
    environment = {**os.environ, "HF_TOKEN": TOKEN_FILE.read_text(encoding="utf-8").strip()}
    if not CHECKOUT.exists():
        run("git", "clone", "--depth", "1", "--branch", BRANCH, REPOSITORY, str(CHECKOUT))
    run("pip", "install", "-q", "-r", "requirements-training.txt", "-r", "requirements.txt", cwd=CHECKOUT)
    # The generator is deterministic, so a new session trains on identical rows.
    run("python", "-m", "training.varied_journeys", "--output-dir", "data/varied-v3", cwd=CHECKOUT)
    run(
        "python", "-u", "-m", "training.sft", "--config", "training/sft_v3_config.json",
        "--resume-from-hub", cwd=CHECKOUT, env=environment,
    )


if __name__ == "__main__":
    main()
