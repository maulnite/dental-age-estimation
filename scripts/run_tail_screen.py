"""Two sequential matched continuations, cloud restore, summary and independent audit."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"src"))
import pandas as pd
from dental_age.backbone_study import atomic_json, checked_payload
from dental_age.cross_validation import named_metrics
from dental_age.data import load_config
from dental_age.provenance import environment, file_hash, git_state, utc_now, write_json
from dental_age.tail_specialization import ARMS, METADATA, SCOPE, SUMMARY_SCOPE, paired_comparisons, verify_spec
from dental_age.tracking import log_files, start_run
from run_backbone_study import process_identity, restore_result


def aggregate(path):
    spec, _ = verify_spec(path)
    batch = Path(spec["output"])
    base = pd.read_csv(batch/"jobs"/ARMS[0]/"base_predictions.csv")
    predictions = {"base": base.prediction.to_numpy()}
    records, cams, sampler_rows = {}, {}, []
    for arm in ARMS:
        directory = batch/"jobs"/arm
        result, _ = checked_payload(directory, SCOPE)
        records[arm] = {**result, "directory": str(directory), "checksums_sha256": file_hash(directory/"checksums.json")}
        frame = pd.read_csv(directory/"validation_predictions.csv")
        pd.testing.assert_frame_equal(frame[METADATA], base[METADATA])
        predictions[arm] = frame.prediction.to_numpy()
        cams[arm] = json.loads((directory/"cam-summary.json").read_text())
        sampler_rows.extend({"arm": arm, **row} for row in json.loads((directory/"sampler-audit.json").read_text())["age_bins"])
    directory = batch/"aggregate"
    directory.mkdir(exist_ok=False)
    config = {"scope": SUMMARY_SCOPE, "seed": spec["seed"], "spec": spec,
        "tracking": {**load_config("configs/baseline.yaml")["tracking"], "group": spec["name"]}}
    write_json(directory/"config.json", config)
    write_json(directory/"provenance.json", {"created_at": utc_now(), "git": git_state(), "environment": environment(),
        "source_sha256": spec["source_sha256"], "spec_sha256": file_hash(path), "manifest_sha256": spec["manifest_sha256"]})
    with start_run(config, directory, "tail-screen-summary", spec["name"]) as run:
        for result in records.values(): run.use_artifact(result["artifact"], type="model")
        comparisons = paired_comparisons(base, predictions)
        output = base[METADATA].copy()
        for name, values in predictions.items(): output[f"prediction_{name}"] = values
        output.to_csv(directory/"fold0_predictions.csv", index=False)
        metrics = {name: named_metrics(base.age_years, values) for name, values in predictions.items()}
        write_json(directory/"metrics.json", metrics)
        write_json(directory/"input-results.json", records)
        write_json(directory/"cam-summary.json", cams)
        pd.DataFrame(comparisons).to_csv(directory/"paired-bootstrap.csv", index=False)
        pd.DataFrame(sampler_rows).to_csv(directory/"sampler-comparison.csv", index=False)
        subgroups = []
        for name, values in predictions.items():
            for column in ["source", "age_bin"]:
                for value in base[column].drop_duplicates():
                    mask = base[column].to_numpy() == value
                    subgroups.append({"method": name, "group": column, "value": str(value), **named_metrics(base.loc[mask, "age_years"], values[mask])})
        pd.DataFrame(subgroups).to_csv(directory/"subgroup-metrics.csv", index=False)
        lines = ["# Matched fold-0 guarded tail continuation", "", "Two five-epoch arms from the identical 08E dual-view checkpoint; seed 20260903.",
            "Primary: guarded mild-tail minus guarded LDS-only, 45+ macro MAE.", "",
            "| Method | MAE | RMSE | Macro MAE | 45+ macro MAE |", "| :-- | --: | --: | --: | --: |"]
        for name, row in metrics.items(): lines.append(f"| {name} | {row['mae']:.4f} | {row['rmse']:.4f} | {row['macro_mae']:.4f} | {row['tail_45plus_macro_mae']:.4f} |")
        lines += ["", "Both arms use identical LR reset, optimizer, batch, selection and fallback; only the extra sampling factor differs.",
            "Single-fold validation-selected screening. Conditional group-bootstrap intervals omit training/selection/seed uncertainty.",
            "Five-fold promotion is separate. Grad-CAM panels stay local/private and do not prove anatomical or causal attribution.", ""]
        (directory/"report.md").write_text("\n".join(lines))
        for name, row in metrics.items(): run.summary.update({f"{name}/{k}": v for k, v in row.items() if v is not None})
        run.summary.update({"holdout_evaluated": False, "training_seed": spec["seed"], "automatic_full_cv": False})
        names = ["config.json", "provenance.json", "fold0_predictions.csv", "metrics.json", "input-results.json", "cam-summary.json",
            "paired-bootstrap.csv", "sampler-comparison.csv", "subgroup-metrics.csv", "report.md"]
        write_json(directory/"checksums.json", {n: file_hash(directory/n) for n in names})
        artifact = log_files(run, spec["name"], "cross-validation", [directory/n for n in names+["checksums.json"]], metadata={"scope": SUMMARY_SCOPE})
        artifact.wait()
        result = {"status": "complete", "scope": SUMMARY_SCOPE, "run_id": run.id, "wandb_url": run.url,
            "artifact": artifact.qualified_name, "holdout_evaluated": False}
    write_json(directory/"result.json", result)
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--spec", default="configs/tail-screen.yaml")
    args = parser.parse_args()
    if Path.cwd().resolve() != Path(__file__).resolve().parents[1] or git_state()["dirty"]: raise SystemExit("Run committed sources from project root")
    spec, _ = verify_spec(args.spec)
    batch = Path(spec["output"])
    batch.mkdir(parents=True, exist_ok=False)
    logs = batch/"logs"
    logs.mkdir()
    state = {"status": "starting", "started_at": utc_now(), "controller_pid": os.getpid(),
        "controller_start_ticks": process_identity(os.getpid()), "active_arm": None,
        "jobs": {arm: {"status": "queued"} for arm in ARMS}}
    def update():
        state["updated_at"] = utc_now()
        atomic_json(batch/"status.json", state)
    def wait_clean():
        while git_state()["dirty"]:
            state["status"] = "waiting-for-clean-git"
            update()
            time.sleep(5)
        verify_spec(args.spec)
    update()
    try:
        for arm in ARMS:
            wait_clean()
            while True:
                free = subprocess.check_output(["nvidia-smi", "--query-gpu=memory.free", "--format=csv,noheader,nounits"], text=True).strip().splitlines()
                if len(free) != 1: raise RuntimeError("GPU mapping changed; inspect shared server")
                if int(free[0]) >= spec["minimum_free_gpu_mib"]: break
                state["status"] = "waiting-for-gpu-memory"
                update()
                time.sleep(20)
            wait_clean()
            with (logs/f"{arm}.log").open("a") as output:
                child = subprocess.Popen([sys.executable, "-u", "scripts/tail_screen_job.py", "--spec", args.spec, "--arm", arm],
                    stdout=output, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL)
                state.update(status="running", active_arm=arm)
                state["jobs"][arm].update(status="running", pid=child.pid, process_start_ticks=process_identity(child.pid))
                update()
                while child.poll() is None:
                    update()
                    time.sleep(5)
                if child.returncode: raise RuntimeError(f"Continuation {arm} failed; preserve partial output and inspect log")
            directory = batch/"jobs"/arm
            result, _ = checked_payload(directory, SCOPE)
            state["status"] = "verifying-cloud-restore"
            update()
            proof = restore_result(result, logs)
            state["jobs"][arm].update(status="complete", result=result, restored_payloads=proof["verified_files"])
            state["active_arm"] = None
            update()
        wait_clean()
        state["status"] = "aggregating"
        update()
        result = aggregate(args.spec)
        restore_result(result, logs)
        state.update(status="independent-verification", result=result)
        update()
        with (logs/"independent-verification.log").open("a") as output:
            subprocess.run([sys.executable, "scripts/verify_tail_screen.py", "--spec", args.spec,
                "--output", str(batch/"verification.json")], stdout=output, stderr=subprocess.STDOUT, check=True)
        state.update(status="complete", completed_at=utc_now())
        update()
    except BaseException as error:
        state.update(status="failed", error_type=type(error).__name__, error=str(error), failed_at=utc_now())
        update()
        raise


if __name__ == "__main__": main()
