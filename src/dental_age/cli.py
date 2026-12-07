"""A small command interface with explicit configs and safe defaults."""
import argparse
import json
from pathlib import Path

from .data import load_config
from .provenance import environment, git_state, write_json


def main():
    parser = argparse.ArgumentParser(prog="dental-age")
    sub = parser.add_subparsers(dest="command", required=True)
    audit = sub.add_parser("prepare", help="Hash/decode source images and freeze historical split reconstructions")
    audit.add_argument("--config", default="configs/data.yaml")
    audit.add_argument("--output", default="data/processed/legacy-v2")
    audit.add_argument("--tracking-mode", choices=["online", "offline", "disabled"])
    train = sub.add_parser("train", help="Train on the development manifest only")
    train.add_argument("--config", default="configs/baseline.yaml")
    train.add_argument("--fold", type=int)
    train.add_argument("--smoke", action="store_true", help="Two bounded batches; explicitly not a scientific result")
    train.add_argument("--tracking-mode", choices=["online", "offline", "disabled"])
    train.add_argument("--pixel-cache-audit")
    train.add_argument("--pixel-cache-audit-sha256")
    train.add_argument("--pixel-cache-artifact")
    sub.add_parser("doctor", help="Display credential-free runtime provenance")
    args = parser.parse_args()
    if args.command == "doctor":
        print(json.dumps({"environment": environment(), "git": git_state()}, indent=2))
    elif args.command == "prepare":
        from .data import prepare_data
        from .tracking import log_files, start_run
        config = load_config(args.config)
        if args.tracking_mode:
            config["tracking"]["mode"] = args.tracking_mode
        with start_run(config, "runs/data-audit", "data-audit", "server-00-data-reconstruction") as run:
            summary = prepare_data(config, args.output)
            run.summary.update({k:summary[k] for k in ["raw_rows", "verified_images", "clean_v2", "clean_v3", "development", "historical_holdout", "group_leakage"]})
            artifact = log_files(run, "server-cleanv3-provenance", "data-provenance",
                                 [Path(args.output)/"audit-summary.json", Path(args.output)/"data-config.json"])
            if config.get("tracking", {}).get("mode", "online") == "online":
                artifact.wait()
                ref = artifact.qualified_name
            else:
                ref = None
            write_json(Path(args.output)/"wandb-run.json", {"id":run.id, "url":run.url, "artifact":ref})
            print(json.dumps(summary, indent=2))
    elif args.command == "train":
        from .training import train_model
        config = load_config(args.config)
        if args.tracking_mode:
            config["tracking"]["mode"] = args.tracking_mode
        if args.fold is not None:
            config["validation_fold"] = args.fold
        if bool(args.pixel_cache_audit) != bool(args.pixel_cache_audit_sha256):
            raise ValueError("Pixel cache requires its audit path and pinned SHA-256")
        if args.pixel_cache_audit:
            config["execution"] = {"pixel_cache": {"audit": args.pixel_cache_audit,
                                                   "audit_sha256": args.pixel_cache_audit_sha256}}
            if args.pixel_cache_artifact:
                config["execution"]["pixel_cache"]["artifact"] = args.pixel_cache_artifact
        train_model(config, smoke=args.smoke)


if __name__ == "__main__":
    main()
