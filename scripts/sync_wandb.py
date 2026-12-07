"""Sync an explicitly selected offline run using only the project credential."""
import argparse
import os
from pathlib import Path
import subprocess
import sys


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("run_directory")
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    path = Path(args.run_directory).resolve()
    if not path.is_relative_to((root/"runs").resolve()) or not path.is_dir():
        raise SystemExit("Expected an existing offline run directory under this project's runs/")
    secret = root/".secrets/wandb-api-key"
    key = os.environ.get("WANDB_API_KEY") or (secret.read_text().strip() if secret.is_file() else None)
    if not key:
        raise SystemExit("Run scripts/login_wandb.py first; shared credentials are not used.")
    env = os.environ.copy()
    env.update(WANDB_API_KEY=key, WANDB_BASE_URL="https://api.wandb.ai")
    subprocess.run([sys.executable,"-m","wandb","sync",str(path),
                    "--entity","rizalespeub-brawijaya-university",
                    "--project","orie-dental-age-estimation"], env=env, check=True)


if __name__ == "__main__":
    main()
