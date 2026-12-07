"""Sync an explicitly selected offline run using only the project credential."""
import argparse
import os
from pathlib import Path
import subprocess
import sys
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from dental_age.tracking import configure_storage


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("run_directory")
    parser.add_argument("--config", default="configs/baseline.yaml")
    parser.add_argument("--include-synced", action="store_true")
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    path = Path(args.run_directory).resolve()
    if not path.is_relative_to((root/"runs").resolve()) or not path.is_dir():
        raise SystemExit("Expected an existing offline run directory under this project's runs/")
    secret = root/".secrets/wandb-api-key"
    key = os.environ.get("WANDB_API_KEY") or (secret.read_text().strip() if secret.is_file() else None)
    if not key:
        raise SystemExit("Run scripts/login_wandb.py first; shared credentials are not used.")
    configure_storage(root)
    env = os.environ.copy()
    env.update(WANDB_API_KEY=key, WANDB_BASE_URL="https://api.wandb.ai")
    settings = yaml.safe_load(Path(args.config).read_text())["tracking"]
    command = [sys.executable,"-m","wandb","sync",str(path),
               "--entity",settings["entity"],"--project",settings["project"]]
    if args.include_synced:
        command.append("--include-synced")
    subprocess.run(command, env=env, check=True)
    # CLI success alone did not prove access on the old workspace; verify remotely.
    import wandb
    os.environ["WANDB_BASE_URL"] = "https://api.wandb.ai"
    run_files = list(path.glob("run-*.wandb"))
    if len(run_files) != 1:
        raise SystemExit("Expected exactly one local .wandb run file")
    run_id = run_files[0].stem.removeprefix("run-")
    try:
        remote = wandb.Api(api_key=key, timeout=30).run(f"{settings['entity']}/{settings['project']}/{run_id}")
        print("Verified remote run:",remote.url)
    except Exception as error:
        raise SystemExit(f"Sync CLI finished but remote verification failed ({type(error).__name__})") from None


if __name__ == "__main__":
    main()
