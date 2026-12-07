"""Finish artifact upload for completed training, preserving original run files."""
import argparse
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from dental_age.metrics import regression_metrics
from dental_age.provenance import file_hash, git_state, utc_now, write_json
from dental_age.tracking import log_files, start_run


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("directory")
    args = parser.parse_args()
    directory = Path(args.directory).resolve()
    root = Path(__file__).resolve().parents[1]
    if Path.cwd().resolve() != root or not directory.is_relative_to(root / "runs"):
        raise SystemExit("Run from the project root and select a local run directory.")
    if (directory / "result.json").exists():
        raise SystemExit("Run already has a completion record; refusing to overwrite it.")
    config = json.loads((directory / "config.json").read_text())
    if config.get("scope") != "development-baseline" or config["tracking"]["mode"] != "online":
        raise SystemExit("Expected an online scientific development baseline.")
    provenance = json.loads((directory / "provenance.json").read_text())
    checksums = json.loads((directory / "checksums.json").read_text())
    required = {"config.json", "provenance.json", "history.csv", "best-metrics.json",
                "subgroup-metrics.json", "dummy-validation.json", "validation_predictions.csv", "best.pt", "last.pt"}
    if not required.issubset(checksums):
        raise SystemExit("Incomplete local model bundle.")
    for name, expected in checksums.items():
        path = (directory / name).resolve()
        if not path.is_relative_to(directory) or not path.is_file() or file_hash(path) != expected:
            raise SystemExit(f"Local integrity failure: {Path(name).name}")
    history = pd.read_csv(directory / "history.csv")
    # These are this project's own checkpoints; mapping to CPU allocates no GPU memory.
    best = torch.load(directory / "best.pt", map_location="cpu")
    last = torch.load(directory / "last.pt", map_location="cpu")
    epochs, selected_epoch = int(last["epoch"]), int(best["epoch"])
    if list(history.epoch) != list(range(1, epochs + 1)) or (history.optimizer_steps <= 0).any():
        raise SystemExit("Training history is incomplete.")
    if epochs != config["training"]["epochs"] and last["bad_epochs"] < config["training"]["patience"]:
        raise SystemExit("Training stopped before its epoch cap or early stopping criterion.")
    if best["config"] != config or last["config"] != config:
        raise SystemExit("Checkpoint configuration differs from the run record.")
    predictions = pd.read_csv(directory / "validation_predictions.csv")
    computed = regression_metrics(predictions.age_years, predictions.prediction)
    metrics = json.loads((directory / "best-metrics.json").read_text())
    for key in computed:
        if computed[key] is None and metrics[key] is None:
            continue
        if not np.isclose(computed[key], metrics[key], rtol=1e-8, atol=1e-9):
            raise SystemExit("Saved predictions do not reproduce their metrics.")
    row = history.loc[history.epoch == selected_epoch]
    if len(row) != 1 or not np.isclose(row.val_mae.iloc[0], metrics["mae"], rtol=1e-8, atol=1e-9):
        raise SystemExit("Selected checkpoint does not match validation history.")
    run_id = provenance["run_id"]
    if json.loads((directory / "wandb-run.json").read_text())["id"] != run_id:
        raise SystemExit("Local run IDs disagree.")
    stamp = utc_now().replace(":", "").replace("-", "")
    recovery = {"created_at": utc_now(), "recovery_git": git_state(), "training_git": provenance["git"],
                "reason": "W&B 0.23.1 seeded artifact client ID collision; upstream wandb/wandb#11039",
                "retraining": False, "original_checksums_sha256": file_hash(directory / "checksums.json")}
    write_json(directory / "upload-recovery-provenance.json", recovery)
    fold = int(config["validation_fold"])
    with start_run(config, directory / f"upload-recovery-{stamp}", "train", directory.name, run_id, resume=True) as run:
        run.summary.update({"artifact_upload_recovered": True, "artifact_recovery_git": recovery["recovery_git"]["commit"],
                            "training_repeated": False, "best_epoch": selected_epoch, "completed_epochs": epochs})
        artifact = log_files(run, f"server-{config['name']}-f{fold}-{run_id}", "model",
                            [directory / name for name in [*checksums, "checksums.json"]],
                            metadata={"scope": config["scope"], "manifest_sha256": provenance["manifest_sha256"],
                                      "artifact_recovery": recovery})
        artifact.wait()
        result = {"status": "complete", "scope": config["scope"], "best_metrics": metrics,
                  "epochs": epochs, "best_epoch": selected_epoch, "artifact": artifact.qualified_name,
                  "wandb_url": run.url, "holdout_evaluated": False, "artifact_upload_recovered": True}
    write_json(directory / "result.json", result)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
