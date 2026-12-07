"""Recover a final W&B run bundle and verify its SHA-256 manifest."""
import argparse
import json
import os
import re
from pathlib import Path
import sys

import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from dental_age.provenance import file_hash, utc_now, write_json
from dental_age.tracking import configure_storage


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("run_id")
    parser.add_argument("--config", default="configs/baseline.yaml")
    parser.add_argument("--output")
    args = parser.parse_args()
    if not re.fullmatch(r"[A-Za-z0-9_-]+",args.run_id):
        raise SystemExit("Expected a run ID, not a path or URL.")
    root = Path(__file__).resolve().parents[1]
    config = yaml.safe_load(Path(args.config).read_text())["tracking"]
    secret = root/".secrets/wandb-api-key"
    key = os.environ.get("WANDB_API_KEY") or (secret.read_text().strip() if secret.is_file() else None)
    if not key:
        raise SystemExit("Run scripts/login_wandb.py first; shared credentials are not used.")
    destination = Path(args.output or f"artifacts/restored/{args.run_id}").resolve()
    if destination.exists():
        raise SystemExit("Restore destination already exists; refusing to overwrite.")
    configure_storage(root)
    os.environ["WANDB_BASE_URL"] = config["base_url"]
    import wandb
    api = wandb.Api(api_key=key, timeout=30)
    run = api.run(f"{config['entity']}/{config['project']}/{args.run_id}")
    bundles = [a for a in run.logged_artifacts() if a.type in {"model", "smoke", "historical-model", "cross-validation", "backbone-probe", "backbone-study"}]
    if len(bundles) != 1:
        raise SystemExit(f"Expected one completed model/smoke/historical/OOF bundle; found {len(bundles)}.")
    artifact = bundles[0]
    artifact.download(root=str(destination))
    checksums = json.loads((destination/"checksums.json").read_text())
    if not checksums:
        raise SystemExit("Empty checksum manifest")
    for name, expected in checksums.items():
        path = (destination/name).resolve()
        if not path.is_relative_to(destination) or not path.is_file() or file_hash(path) != expected:
            raise SystemExit(f"Restored artifact failed integrity verification: {Path(name).name}")
    verified = {"verified_at":utc_now(), "run_url":run.url, "artifact":artifact.qualified_name,
                "verified_files":len(checksums), "all_sha256_match":True,
                "scope":artifact.metadata.get("scope"), "destination":str(destination)}
    write_json(destination/"RESTORE_VERIFICATION.json", verified)
    print(json.dumps(verified, indent=2))


if __name__ == "__main__":
    main()
