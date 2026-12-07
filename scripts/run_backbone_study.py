"""Durable sequential controller: six probes, 25 new folds, four diagnostics."""
import argparse
import fcntl
import json
import os
from pathlib import Path
import subprocess
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from dental_age.backbone_study import atomic_json, checked_payload, jobs, resolved_config, validate_native_or_diagnostic, verify_study
from dental_age.backbone_probes import validate_probe
from dental_age.backbone_reporting import model_oof, study_summary
from dental_age.cross_validation import validate_fold, verify_protocol, combine_predictions, _same_metrics, named_metrics
from dental_age.data import load_config, load_development
from dental_age.provenance import environment, file_hash, git_state, utc_now


def process_identity(pid):
    try:
        fields = Path(f"/proc/{int(pid)}/stat").read_text().split(") ", 1)[1].split()
        return None if fields[0] == "Z" else fields[19]
    except (FileNotFoundError, ProcessLookupError):
        return None


def restore_result(result, log_directory):
    destination = Path("artifacts/restored") / result["run_id"]
    proof = destination / "RESTORE_VERIFICATION.json"
    if proof.exists():
        stored = json.loads(proof.read_text())
        if stored["artifact"] != result["artifact"] or not stored["all_sha256_match"]:
            raise ValueError("Existing restore proof belongs to different bytes/artifact")
        for name, digest in json.loads((destination / "checksums.json").read_text()).items():
            path = (destination / name).resolve()
            if not path.is_relative_to(destination.resolve()) or file_hash(path) != digest:
                raise ValueError("Previously restored payload changed")
        return stored
    if destination.exists():
        raise ValueError("Incomplete restore exists; refusing to overwrite or hide it")
    with (log_directory / f"restore-{result['run_id']}.log").open("a") as output:
        subprocess.run([sys.executable, "-u", "scripts/restore_run.py", result["run_id"]],
                       stdout=output, stderr=subprocess.STDOUT, check=True)
    stored = json.loads(proof.read_text())
    if stored["artifact"] != result["artifact"] or not stored["all_sha256_match"]:
        raise ValueError("Cloud restore verification failed")
    return stored


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--study", default="configs/backbone-study.yaml")
    args = parser.parse_args()
    if Path.cwd().resolve() != Path(__file__).resolve().parents[1]:
        raise SystemExit("Run from the project root")
    study, policy = verify_study(args.study)
    batch = Path(study["output"])
    batch.mkdir(parents=True, exist_ok=True)
    lock = (batch / "controller.lock").open("a")
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        raise SystemExit("Another controller owns this study") from None
    if (batch / "aggregate/result.json").exists():
        raise SystemExit("Study already completed; inspect its aggregate/result.json")
    frozen = batch / "protocol.json"
    if frozen.exists():
        if json.loads(frozen.read_text())["sha256"] != file_hash(args.study):
            raise SystemExit("Frozen study specification changed after launch")
    else:
        atomic_json(frozen, {"created_at": utc_now(), "sha256": file_hash(args.study), "study": study})
    log_directory = batch / "logs"
    log_directory.mkdir(exist_ok=True)
    queue = jobs(study)
    state = {"study": study["name"], "seed": study["seed"], "status": "starting",
             "controller_pid": os.getpid(), "controller_start_ticks": process_identity(os.getpid()),
             "started_at": utc_now(), "launch_git": git_state(), "study_sha256": file_hash(args.study),
             "jobs": {key: {"status": "queued", "kind": kind, "model_id": model, "fold": fold} for key, kind, model, fold in queue},
             "model_oof": {}, "active_job": None}

    def update():
        state["updated_at"] = utc_now()
        atomic_json(batch / "status.json", state)

    def wait_clean():
        while git_state()["dirty"]:
            state["status"] = "waiting-for-clean-git"
            update()
            time.sleep(5)
        verify_study(args.study)
        state["status"] = "running"

    update()
    try:
        baseline = load_config(policy["base_config"])
        manifest, _, _ = load_development(baseline["data"]["prepared_dir"])
        old_plan = load_config(study["baseline_protocol"])
        old_execution = load_config(study["baseline_execution"])
        old_config = verify_protocol(old_plan, old_execution)
        old_state = json.loads((Path(old_plan["output"]) / "status.json").read_text())
        reference_packages = json.loads(Path(study["preflight"]).read_text())["environment"]["packages"]
        if environment()["packages"] != reference_packages:
            raise ValueError("Runtime packages changed after preflight")
        native_records = {model: [] for model in study["models"]}
        native_parts = {model: [] for model in study["models"]}
        probes, diagnostics = {}, {}
        for key, kind, model_id, fold in queue:
            wait_clean()
            entry = state["jobs"][key]
            if kind == "native" and model_id == "efficientnet_b0_imagenet":
                directory = old_state["folds"][str(fold)]["directory"]
                record, predictions = validate_fold(directory, fold, old_config, manifest, old_plan, old_execution)
                original_packages = json.loads((Path(directory) / "provenance.json").read_text())["environment"]["packages"]
                if original_packages != reference_packages:
                    raise ValueError("Baseline runtime differs from the new comparison runtime")
                restore_result(record, log_directory)
                entry.update(status="reused", directory=directory, result=record)
                native_records[model_id].append(record)
                native_parts[model_id].append(predictions)
                update()
            else:
                directory = batch / "jobs" / key
                if directory.exists() and not (directory / "result.json").exists():
                    raise RuntimeError(f"Incomplete job {key} exists. Preserve it and review recovery; automatic retraining is disabled.")
                if not directory.exists():
                    command = [sys.executable, "-u", "scripts/backbone_job.py", "--study", args.study,
                               "--kind", kind, "--model", model_id, "--fold", str(fold), "--output", str(directory)]
                    with (log_directory / f"{key}.log").open("a") as output:
                        child = subprocess.Popen(command, stdin=subprocess.DEVNULL, stdout=output, stderr=subprocess.STDOUT)
                        entry.update(status="running", pid=child.pid, process_start_ticks=process_identity(child.pid),
                                     directory=str(directory), started_at=utc_now())
                        state["active_job"] = key
                        update()
                        while child.poll() is None:
                            update()
                            time.sleep(5)
                        if child.returncode:
                            raise RuntimeError(f"Job {key} exited with code {child.returncode}; inspect logs/{key}.log")
                if kind == "probe":
                    result = validate_probe(directory, args.study, model_id, manifest)
                    probes[model_id] = result
                else:
                    config = resolved_config(args.study, model_id, kind, fold)
                    record, predictions = validate_native_or_diagnostic(directory, config, manifest)
                    result = json.loads((directory / "result.json").read_text())
                    if kind == "native":
                        native_records[model_id].append(record)
                        native_parts[model_id].append(predictions)
                    else:
                        diagnostics[model_id] = record
                entry["status"] = "verifying-cloud-restore"
                update()
                proof = restore_result(result, log_directory)
                entry.update(status="complete", result=result, restore_verified_files=proof["verified_files"], finished_at=utc_now())
                state["active_job"] = None
                update()
            if kind == "native" and fold == 4:
                if model_id == "efficientnet_b0_imagenet":
                    directory = Path(old_plan["output"]) / "aggregate"
                    result, _ = checked_payload(directory, "validation-selected-development-oof")
                    combined = combine_predictions(native_parts[model_id], manifest)
                    stored = json.loads((directory / "metrics.json").read_text())["model"]
                    if not _same_metrics(named_metrics(combined.age_years, combined.prediction), stored):
                        raise ValueError("Baseline aggregate differs from independently validated folds")
                else:
                    result = model_oof(args.study, model_id, native_records[model_id], native_parts[model_id], manifest)
                    directory = batch / "aggregates" / model_id
                restore_result(result, log_directory)
                state["model_oof"][model_id] = {**result, "directory": str(directory)}
                update()
            print(json.dumps({"job": key, "status": entry["status"]}), flush=True)
        wait_clean()
        state["status"] = "aggregating"
        update()
        result = study_summary(args.study, state["model_oof"], probes, diagnostics, native_records)
        restore_result(result, log_directory)
        state.update(status="complete", active_job=None, result=result, completed_at=utc_now())
        update()
        print(json.dumps(result), flush=True)
    except BaseException as error:
        if state["active_job"]:
            state["jobs"][state["active_job"]]["status"] = "failed"
        state.update(status="failed", error_type=type(error).__name__, error=str(error), failed_at=utc_now())
        update()
        raise


if __name__ == "__main__":
    main()
