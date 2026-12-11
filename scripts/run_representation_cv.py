"""Sequential 08E queue: reuse two folds, train eight, restore and verify full OOF."""
import argparse
import fcntl
import json
import os
from pathlib import Path
import subprocess
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"src"))
from dental_age.backbone_study import atomic_json
from dental_age.data import load_development
from dental_age.fixed_ensemble import load_inputs as load_global_inputs
from dental_age.provenance import file_hash, git_state, utc_now
from dental_age.representation_cv import (VARIANTS, cv_config, cv_jobs,
    model_oof, study_summary, validate_fold, verify_cv)
from run_backbone_study import process_identity, restore_result


def free_gpu_mib():
    output = subprocess.check_output(["nvidia-smi", "--query-gpu=memory.free", "--format=csv,noheader,nounits"], text=True)
    lines = output.strip().splitlines()
    if len(lines) != 1:
        raise RuntimeError("Expected the audited single-GPU server; inspect device mapping")
    return int(lines[0].strip())


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--spec", default="configs/representation-cv.yaml")
    args = parser.parse_args()
    if Path.cwd().resolve() != Path(__file__).resolve().parents[1] or git_state()["dirty"]:
        raise SystemExit("Launch committed 08E sources from project root")
    spec, _, global_spec = verify_cv(args.spec)
    batch = Path(spec["output"])
    batch.mkdir(parents=True, exist_ok=True)
    lock = (batch/"controller.lock").open("a")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    if (batch/"status.json").exists() or (batch/"aggregate").exists():
        raise SystemExit("Existing queue state: preserve and inspect before recovery")
    atomic_json(batch/"protocol.json", {"sha256": file_hash(args.spec), "spec": spec})
    logs = batch/"logs"
    logs.mkdir(exist_ok=True)
    queue = cv_jobs(spec)
    state = {"status": "starting", "started_at": utc_now(), "seed": spec["seed"], "study": spec["name"],
        "controller_pid": os.getpid(), "controller_start_ticks": process_identity(os.getpid()), "launch_git": git_state(),
        "active_job": None, "model_oof": {}, "jobs": {key: {"variant": variant, "fold": fold, "status": "queued"} for key, variant, fold in queue}}

    def update():
        state["updated_at"] = utc_now()
        atomic_json(batch/"status.json", state)

    def wait_clean():
        while git_state()["dirty"]:
            state["status"] = "waiting-for-clean-git"
            update()
            time.sleep(5)
        verify_cv(args.spec)
        state["status"] = "running"

    update()
    try:
        manifest, _, _ = load_development(spec["prepared_dir"])
        global_manifest, _, _ = load_global_inputs(global_spec)
        if not manifest.sample_id.equals(global_manifest.sample_id):
            raise ValueError("Global OOF/development membership differs")
        records, parts = {v: [] for v in VARIANTS}, {v: [] for v in VARIANTS}
        for key, variant, fold in queue:
            wait_clean()
            entry = state["jobs"][key]
            directory = Path(spec["fold0"][variant]["directory"]) if fold == 0 else batch/"jobs"/key
            entry["directory"] = str(directory)
            if fold:
                if directory.exists():
                    raise RuntimeError("Existing scientific job: preserve and inspect; no automatic retraining")
                while free_gpu_mib() < spec["minimum_free_gpu_mib"]:
                    state["status"] = "waiting-for-gpu-memory"
                    update()
                    time.sleep(20)
                wait_clean()
                with (logs/f"{key}.log").open("a") as output:
                    child = subprocess.Popen([sys.executable, "-u", "scripts/representation_cv_job.py", "--spec", args.spec,
                        "--variant", variant, "--fold", str(fold), "--output", str(directory)],
                        stdin=subprocess.DEVNULL, stdout=output, stderr=subprocess.STDOUT)
                    state["active_job"] = key
                    entry.update(status="running", pid=child.pid, process_start_ticks=process_identity(child.pid), started_at=utc_now())
                    update()
                    while child.poll() is None:
                        update()
                        time.sleep(5)
                    if child.returncode:
                        raise RuntimeError(f"Job {key} failed ({child.returncode}); inspect durable log")
            record, predictions = validate_fold(directory, cv_config(args.spec, variant, fold), manifest)
            entry["status"] = "verifying-cloud-restore"
            update()
            proof = restore_result(json.loads((directory/"result.json").read_text()), logs)
            records[variant].append(record)
            parts[variant].append(predictions)
            entry.update(status="reused" if fold == 0 else "complete", result=record,
                restore_verified_files=proof["verified_files"], completed_at=utc_now())
            state["active_job"] = None
            update()
        for variant in VARIANTS:
            wait_clean()
            state["status"] = "aggregating-model-oof"
            update()
            result = model_oof(args.spec, variant, records[variant], parts[variant], manifest)
            restore_result(result, logs)
            state["model_oof"][variant] = {**result, "directory": str(batch/"aggregates"/variant)}
            update()
        wait_clean()
        state["status"] = "aggregating"
        update()
        result = study_summary(args.spec, state["model_oof"])
        proof = restore_result(result, logs)
        state.update(status="independent-verification", result=result, final_restore_verified_files=proof["verified_files"])
        update()
        with (logs/"independent-verification.log").open("a") as output:
            subprocess.run([sys.executable, "-u", "scripts/verify_representation_cv.py", "--spec", args.spec,
                "--output", str(batch/"verification.json")], stdout=output, stderr=subprocess.STDOUT, check=True)
        state.update(status="complete", completed_at=utc_now())
        update()
    except BaseException as error:
        if state["active_job"]:
            state["jobs"][state["active_job"]]["status"] = "failed"
        state.update(status="failed", error_type=type(error).__name__, error=str(error), failed_at=utc_now())
        update()
        raise


if __name__ == "__main__":
    main()
