"""Write the folder that ``kaggle kernels push`` uploads for one session.

    python3 training/prepare_kaggle.py KAGGLE_USERNAME --session 1

Every session is its own private kernel. Session 2 and later attach the output
of the session before, which is how the run continues. The kernel clones the
commit checked out here, so push it first, and prepare every session of a run
from the same commit.
"""

import argparse
import json
import re
import subprocess
from pathlib import Path


TRAINING = Path(__file__).resolve().parent


def prepare(username: str, session: int, root: Path, config: Path, commit: str) -> Path:
    if session < 1:
        raise ValueError("Sessions are numbered from 1")
    run = Path(json.loads(config.read_text(encoding="utf-8"))["output_dir"])
    name = f"{run.name}-{session}"
    folder = root / name
    folder.mkdir(parents=True, exist_ok=True)
    script = (TRAINING / "kaggle_rl.py").read_text(encoding="utf-8")
    for constant, value in (
        ("COMMIT", f'"{commit}"'),
        ("CONFIG", f'"training/{config.name}"'),
        ("RUN", f'Path("{run}")'),
    ):
        script, count = re.subn(rf"^{constant} = .*$", f"{constant} = {value}", script, flags=re.M)
        assert count == 1
    (folder / "kaggle_rl.py").write_text(script, encoding="utf-8")
    metadata = {
        "id": f"{username}/{name}",
        "title": name,
        "code_file": "kaggle_rl.py",
        "language": "python",
        "kernel_type": "script",
        "is_private": True,
        "enable_gpu": True,
        "enable_internet": True,
        "machine_shape": "NvidiaTeslaT4",
        "kernel_sources": [f"{username}/{run.name}-{session - 1}"] if session > 1 else [],
    }
    (folder / "kernel-metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    return folder


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("username", help="Kaggle username, as in kaggle.com/USERNAME")
    parser.add_argument("--session", type=int, default=1)
    parser.add_argument("--root", type=Path, default=TRAINING.parent / "outputs" / "kaggle")
    parser.add_argument("--config", type=Path, default=TRAINING / "rl_v5_config.json")
    args = parser.parse_args()
    commit = subprocess.run(
        ["git", "rev-parse", "HEAD"], cwd=TRAINING, capture_output=True, text=True, check=True
    ).stdout.strip()
    print(prepare(args.username, args.session, args.root, args.config, commit))


if __name__ == "__main__":
    main()
