"""Resolve an immutable revision and download through the hf-orie CLI identity."""
import argparse
import json
import subprocess
import sys
from pathlib import Path

from huggingface_hub import HfApi

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from dental_age.provenance import utc_now, write_json


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--repo", default="dental-research-filkom/fkg-ub-iium-panoramic-full")
    parser.add_argument("--revision", default="main")
    parser.add_argument("--destination", default="data/raw/hf")
    args = parser.parse_args()
    # Match the isolated wrapper profile; never inherit another account's HF_TOKEN.
    token = (Path.home() / ".config/hf-orie/token").read_text().strip()
    info = HfApi().dataset_info(args.repo, revision=args.revision, token=token)
    subprocess.run([
        "hf-orie", "download", args.repo, "--repo-type", "dataset",
        "--revision", info.sha, "--local-dir", args.destination,
        "--include", "combined/*", "README.md",
    ], check=True)
    record = {"provider": "huggingface", "repo_id": args.repo, "revision": info.sha,
              "downloaded_at": utc_now(), "private": info.private,
              "url": f"https://huggingface.co/datasets/{args.repo}/tree/{info.sha}"}
    Path(args.destination).mkdir(parents=True, exist_ok=True)
    write_json(Path(args.destination) / "source.json", record)
    print(json.dumps(record, indent=2))


if __name__ == "__main__":
    main()
