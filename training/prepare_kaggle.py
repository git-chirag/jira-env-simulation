"""Write the folder that ``kaggle kernels push`` uploads for one session.

    python3 training/prepare_kaggle.py KAGGLE_USERNAME --session 1

Every session is its own private kernel. Session 2 and later attach the output
of the session before, which is how the run continues.
"""

import argparse
import json
import shutil
from pathlib import Path


TRAINING = Path(__file__).resolve().parent


def prepare(username: str, session: int, root: Path) -> Path:
    if session < 1:
        raise ValueError("Sessions are numbered from 1")
    folder = root / f"jira-rl-{session}"
    folder.mkdir(parents=True, exist_ok=True)
    shutil.copy(TRAINING / "kaggle_rl.py", folder)
    metadata = {
        "id": f"{username}/jira-rl-{session}",
        "title": f"Jira RL {session}",
        "code_file": "kaggle_rl.py",
        "language": "python",
        "kernel_type": "script",
        "is_private": True,
        "enable_gpu": True,
        "enable_internet": True,
        "machine_shape": "NvidiaTeslaT4",
        "kernel_sources": [f"{username}/jira-rl-{session - 1}"] if session > 1 else [],
    }
    (folder / "kernel-metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    return folder


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("username", help="Kaggle username, as in kaggle.com/USERNAME")
    parser.add_argument("--session", type=int, default=1)
    parser.add_argument("--root", type=Path, default=TRAINING.parent / "outputs" / "kaggle")
    args = parser.parse_args()
    print(prepare(args.username, args.session, args.root))


if __name__ == "__main__":
    main()
