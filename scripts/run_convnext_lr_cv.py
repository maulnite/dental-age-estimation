"""Eight sequential new fold jobs, two immutable reused folds, and complete OOF."""
import argparse
import fcntl
import json
import os
from pathlib import Path
import subprocess
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from dental_age.backbone_study import atomic_json
from dental_age.convnext_lr_cv import cv_config, cv_jobs, model_oof, study_summary, validate_cv_fold, verify_cv
from dental_age.data import load_development
from dental_age.provenance import file_hash, git_state, utc_now
from run_backbone_study import process_identity, restore_result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--spec", default="configs/convnext-lr-cv.yaml")
    args = parser.parse_args()
    if Path.cwd().resolve() != Path(__file__).resolve().parents[1] or git_state()["dirty"]:
        raise SystemExit("Run committed scientific sources at project root")
    spec, _, _ = verify_cv(args.spec)
    batch = Path(spec["output"])
    batch.mkdir(parents=True, exist_ok=True)
    lock = (batch / "controller.lock").open("a")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    if (batch / "aggregate").exists():
        raise SystemExit("Completed/partial final aggregate exists; inspect before recovery")
    frozen = batch / "protocol.json"
    if frozen.exists() and json.loads(frozen.read_text())["sha256"] != file_hash(args.spec):
        raise SystemExit("CV specification changed after launch")
    atomic_json(frozen, {"sha256": file_hash(args.spec), "spec": spec})
    logs = batch / "logs"
    logs.mkdir(exist_ok=True)
    queue = cv_jobs(spec)
    state = {"study": spec["name"], "seed": spec["seed"], "status": "starting", "started_at": utc_now(),
             "controller_pid": os.getpid(), "controller_start_ticks": process_identity(os.getpid()),
             "launch_git": git_state(), "active_job": None, "model_oof": {},
             "jobs": {key: {"status": "queued", "model_id": model, "fold": fold} for key, model, fold in queue}}

    def update():
        state["updated_at"] = utc_now()
        atomic_json(batch / "status.json", state)

    def wait_clean():
        while git_state()["dirty"]:
            state["status"] = "waiting-for-clean-git"
            update()
            time.sleep(5)
        verify_cv(args.spec)
        state["status"] = "running"

    update()
    try:
        config = cv_config(args.spec, spec["models"][0], 1)
        manifest, _, _ = load_development(config["data"]["prepared_dir"])
        records = {model: [] for model in spec["models"]}
        parts = {model: [] for model in spec["models"]}
        for key, model, fold in queue:
            wait_clean()
            entry = state["jobs"][key]
            directory = Path(spec["fold0"][model]["directory"]) if fold == 0 else batch / "jobs" / key
            entry["directory"] = str(directory)
            if fold and directory.exists() and not (directory / "result.json").exists():
                raise RuntimeError(f"Incomplete job exists: {directory}; preserve and inspect, no automatic retraining")
            if fold and not directory.exists():
                with (logs / f"{key}.log").open("a") as output:
                    child = subprocess.Popen([sys.executable, "-u", "scripts/convnext_lr_cv_job.py", "--spec", args.spec,
                                              "--model", model, "--fold", str(fold), "--output", str(directory)],
                                             stdin=subprocess.DEVNULL, stdout=output, stderr=subprocess.STDOUT)
                    entry.update(status="running", pid=child.pid, process_start_ticks=process_identity(child.pid), started_at=utc_now())
                    state["active_job"] = key
                    update()
                    while child.poll() is None:
                        update()
                        time.sleep(5)
                    if child.returncode:
                        raise RuntimeError(f"Job {key} failed ({child.returncode}); inspect durable logs")
            record, predictions = validate_cv_fold(directory, cv_config(args.spec, model, fold), manifest)
            entry["status"] = "verifying-cloud-restore"
            update()
            proof = restore_result(json.loads((directory / "result.json").read_text()), logs)
            records[model].append(record)
            parts[model].append(predictions)
            entry.update(status="reused" if fold == 0 else "complete", result=record,
                         restore_verified_files=proof["verified_files"], finished_at=utc_now())
            state["active_job"] = None
            update()
            if fold == 4:
                wait_clean()
                state["status"] = "aggregating-model-oof"
                update()
                result = model_oof(args.spec, model, records[model], parts[model], manifest)
                restore_result(result, logs)
                state["model_oof"][model] = {**result, "directory": str(batch / "aggregates" / model)}
                update()
        wait_clean()
        state["status"] = "aggregating"
        update()
        result = study_summary(args.spec, state["model_oof"], records, manifest)
        proof = restore_result(result, logs)
        state.update(status="complete", result=result, completed_at=utc_now(), final_restore_verified_files=proof["verified_files"])
        update()
    except BaseException as error:
        if state["active_job"]:
            state["jobs"][state["active_job"]]["status"] = "failed"
        state.update(status="failed", error_type=type(error).__name__, error=str(error), failed_at=utc_now())
        update()
        raise


if __name__ == "__main__":
    main()
