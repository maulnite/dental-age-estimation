"""Durable sequential two-job controller with original controls and cloud restore."""
import argparse
import fcntl
import json
import os
from pathlib import Path
import subprocess
import sys
import time
import uuid

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import numpy as np
import pandas as pd

from dental_age.backbone_study import atomic_json, resolved_config, validate_native_or_diagnostic
from dental_age.convnext_lr import followup_config, validate_followup, verify_followup
from dental_age.cross_validation import named_metrics, validate_predictions
from dental_age.data import load_development
from dental_age.provenance import environment, file_hash, git_state, utc_now, write_json
from dental_age.tracking import log_files, start_run
from run_backbone_study import process_identity, restore_result


def summarize(spec_path, spec, records):
    directory = Path(spec["output"]) / "aggregate"
    directory.mkdir(exist_ok=False)
    config = followup_config(spec_path, spec["models"][0])
    config["scope"] = "fold0-lr-followup-summary"
    write_json(directory / "config.json", config)
    write_json(directory / "provenance.json", {"created_at": utc_now(), "git": git_state(),
               "environment": environment(), "spec_sha256": file_hash(spec_path), "seed": spec["seed"]})
    write_json(directory / "input-results.json", records)
    rows = []
    for model in spec["models"]:
        for arm in ("control", "lower_lr"):
            record = records[model][arm]
            rows.append({"model": model, "arm": arm, "backbone_lr": 2e-4 if arm == "control" else spec["backbone_lr"],
                         "head_lr": spec["head_lr"], "best_epoch": record["best_epoch"],
                         "epochs": record["completed_epochs"], "prediction_std": record["prediction_std"],
                         "prediction_unique": record["prediction_unique"], "run_id": record["run_id"], **record["metrics"]})
    pd.DataFrame(rows).to_csv(directory / "comparison.csv", index=False)
    lines = ["# Controlled ConvNeXt backbone LR follow-up", "", "Seed 20260903; fold 0 only (345 validation / 1382 training).",
             "Standardized head/target; head LR 2e-4; backbone LR is the sole intended intervention.",
             "Validation-selected development results, separate from the completed native-head OOF ranking.", "",
             "| Model | Arm | MAE | RMSE | 45+ macro MAE | Prediction std | Best epoch |",
             "| :-- | :-- | --: | --: | --: | --: | --: |"]
    for row in rows:
        tail = row["tail_45plus_macro_mae"]
        lines.append(f"| {row['model']} | {row['arm']} | {row['mae']:.4f} | {row['rmse']:.4f} | {tail:.4f} | {row['prediction_std']:.6g} | {row['best_epoch']} |")
    lines += ["", "No five-fold confirmation, new seed, holdout evaluation or stage-08 training is launched automatically.",
              "The shared numeric cosine floor is 1e-6 in both groups; their LR ratio changes during annealing.", ""]
    (directory / "report.md").write_text("\n".join(lines))
    run_id = uuid.uuid4().hex[:8]
    with start_run(config, directory, "lr-followup-summary", spec["name"], run_id) as run:
        for model in spec["models"]:
            for arm in ("control", "lower_lr"):
                record = records[model][arm]
                run.use_artifact(record["artifact"], type="model")
                run.summary.update({f"{model}/{arm}/{k}": v for k, v in record["metrics"].items() if v is not None})
            delta = records[model]["lower_lr"]["metrics"]["mae"] - records[model]["control"]["metrics"]["mae"]
            run.summary[f"{model}/lower_minus_control_mae"] = delta
        paths = [directory / name for name in ("config.json", "provenance.json", "input-results.json", "comparison.csv", "report.md")]
        write_json(directory / "checksums.json", {p.name: file_hash(p) for p in paths})
        artifact = log_files(run, spec["name"], "cross-validation", paths + [directory / "checksums.json"],
                             metadata={"scope": config["scope"], "fold": 0, "holdout_evaluated": False})
        artifact.wait()
        result = {"status": "complete", "scope": config["scope"], "run_id": run.id, "wandb_url": run.url,
                  "artifact": artifact.qualified_name, "holdout_evaluated": False}
    write_json(directory / "result.json", result)
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--spec", default="configs/convnext-lr-followup.yaml")
    args = parser.parse_args()
    if Path.cwd().resolve() != Path(__file__).resolve().parents[1] or git_state()["dirty"]:
        raise SystemExit("Run committed sources from the project root")
    spec, _ = verify_followup(args.spec)
    batch = Path(spec["output"])
    batch.mkdir(parents=True, exist_ok=True)
    lock = (batch / "controller.lock").open("a")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    if (batch / "aggregate").exists():
        raise SystemExit("Completed/partial aggregate exists; inspect it before recovery")
    frozen = batch / "protocol.json"
    if frozen.exists() and json.loads(frozen.read_text())["sha256"] != file_hash(args.spec):
        raise SystemExit("Protocol changed after launch")
    atomic_json(frozen, {"sha256": file_hash(args.spec), "spec": spec})
    logs = batch / "logs"
    logs.mkdir(exist_ok=True)
    state = {"study": spec["name"], "seed": spec["seed"], "status": "starting", "started_at": utc_now(),
             "controller_pid": os.getpid(), "controller_start_ticks": process_identity(os.getpid()),
             "launch_git": git_state(), "active_job": None,
             "jobs": {f"lower-lr-{model}-f0": {"status": "queued", "model_id": model, "fold": 0} for model in spec["models"]}}

    def update():
        state["updated_at"] = utc_now()
        atomic_json(batch / "status.json", state)

    def wait_clean():
        while git_state()["dirty"]:
            state["status"] = "waiting-for-clean-git"
            update()
            time.sleep(5)
        verify_followup(args.spec)
        state["status"] = "running"

    update()
    try:
        config = followup_config(args.spec, spec["models"][0])
        manifest, _, _ = load_development(config["data"]["prepared_dir"])
        records = {}
        for model in spec["models"]:
            wait_clean()
            control_dir = Path(spec["controls"][model]["directory"])
            control, _ = validate_native_or_diagnostic(control_dir, resolved_config(spec["study"], model, "diagnostic", 0), manifest)
            predictions = validate_predictions(pd.read_csv(control_dir / "validation_predictions.csv"), 0, manifest)
            control.update(prediction_std=float(predictions.prediction.to_numpy(dtype=np.float64).std()),
                           prediction_unique=int(predictions.prediction.nunique()), metrics=named_metrics(predictions.age_years, predictions.prediction))
            restore_result(control, logs)
            key = f"lower-lr-{model}-f0"
            entry = state["jobs"][key]
            directory = batch / "jobs" / key
            if directory.exists() and not (directory / "result.json").exists():
                raise RuntimeError(f"Incomplete job exists: {directory}; automatic retraining disabled")
            if not directory.exists():
                with (logs / f"{key}.log").open("a") as output:
                    child = subprocess.Popen([sys.executable, "-u", "scripts/convnext_lr_job.py", "--spec", args.spec,
                                              "--model", model, "--output", str(directory)],
                                             stdin=subprocess.DEVNULL, stdout=output, stderr=subprocess.STDOUT)
                    entry.update(status="running", pid=child.pid, process_start_ticks=process_identity(child.pid),
                                 directory=str(directory), started_at=utc_now())
                    state["active_job"] = key
                    update()
                    while child.poll() is None:
                        update()
                        time.sleep(5)
                    if child.returncode:
                        raise RuntimeError(f"Job {key} failed ({child.returncode}); inspect logs")
            record = validate_followup(directory, followup_config(args.spec, model), manifest)
            entry["status"] = "verifying-cloud-restore"
            update()
            proof = restore_result(json.loads((directory / "result.json").read_text()), logs)
            records[model] = {"control": control, "lower_lr": record}
            entry.update(status="complete", result=record, restore_verified_files=proof["verified_files"], finished_at=utc_now())
            state["active_job"] = None
            update()
        wait_clean()
        state["status"] = "aggregating"
        update()
        result = summarize(args.spec, spec, records)
        restore_result(result, logs)
        state.update(status="complete", result=result, completed_at=utc_now())
        update()
    except BaseException as error:
        if state["active_job"]:
            state["jobs"][state["active_job"]]["status"] = "failed"
        state.update(status="failed", error_type=type(error).__name__, error=str(error), failed_at=utc_now())
        update()
        raise


if __name__ == "__main__":
    main()
