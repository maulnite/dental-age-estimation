"""Sequential source-only queue, automatic cloud restore and independent verification."""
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
from dental_age.cross_site import DIRECTIONS, SCOPE, SUMMARY, verify_spec
from dental_age.provenance import environment, file_hash, git_state, utc_now, write_json
from dental_age.tracking import log_files, start_run
from run_backbone_study import process_identity, restore_result


def aggregate(path):
    spec, template = verify_spec(path)
    batch = Path(spec["output"])
    directory = batch/"aggregate"
    directory.mkdir(exist_ok=False)
    records, metrics, comparisons, subgroups, inputs = [], {}, [], [], {}
    for direction in DIRECTIONS:
        source = batch/"jobs"/direction
        result, _ = checked_payload(source, SCOPE)
        inputs[direction] = {**result, "directory": str(source), "checksums_sha256": file_hash(source/"checksums.json")}
        metrics[direction] = result["metrics"]
        for role in ["source_validation", "target"]:
            for method in ["model", "source_median"]:
                records.append({"direction": direction, "role": role, "method": method, **result["metrics"][role][method]})
        comparisons.extend({"direction": direction, **r} for r in pd.read_csv(source/"paired-bootstrap.csv").to_dict("records"))
        subgroups.extend({"direction": direction, **r} for r in pd.read_csv(source/"subgroups.csv").to_dict("records"))
    config = {"seed": 20260903, "scope": SUMMARY, "spec": spec, "tracking": {**template["tracking"], "group": spec["name"]}}
    with start_run(config, directory, "cross-site-summary", spec["name"]) as run:
        for result in inputs.values(): run.use_artifact(result["artifact"], type="model")
        write_json(directory/"config.json", config)
        write_json(directory/"provenance.json", {"created_at": utc_now(), "git": git_state(), "environment": environment(),
            "source_sha256": spec["source_sha256"], "spec_sha256": file_hash(path), "manifest_sha256": spec["manifest_sha256"]})
        write_json(directory/"metrics.json", metrics)
        write_json(directory/"input-results.json", inputs)
        pd.DataFrame(records).to_csv(directory/"scoreboard.csv", index=False)
        pd.DataFrame(comparisons).to_csv(directory/"paired-bootstrap.csv", index=False)
        pd.DataFrame(subgroups).to_csv(directory/"subgroups.csv", index=False)
        lines = ["# Bidirectional source-only cross-site screening", "", "Source validation selects checkpoints; target scored only afterwards.",
            "One seed 20260903, frozen development fold 0, no historical holdout.", "",
            "| Direction | Source-val MAE | Target MAE | Target macro MAE | Target median macro MAE |", "| :-- | --: | --: | --: | --: |"]
        for direction, m in metrics.items():
            lines.append(f"| {direction} | {m['source_validation']['model']['mae']:.4f} | {m['target']['model']['mae']:.4f} | {m['target']['model']['macro_mae']:.4f} | {m['target']['source_median']['macro_mae']:.4f} |")
            for key, value in m["target"]["model"].items():
                if value is not None: run.summary[f"{direction}/target/{key}"] = value
        lines += ["", "The two directions are co-primary exploratory questions, with unadjusted conditional group intervals.",
            "Site, age distribution and training size vary together. No causal site-difficulty claim or mixed-site OOF comparison.", ""]
        (directory/"report.md").write_text("\n".join(lines))
        names = ["config.json", "provenance.json", "metrics.json", "input-results.json", "scoreboard.csv", "paired-bootstrap.csv", "subgroups.csv", "report.md"]
        write_json(directory/"checksums.json", {n: file_hash(directory/n) for n in names})
        artifact = log_files(run, spec["name"], "cross-validation", [directory/n for n in names+["checksums.json"]], metadata={"scope": SUMMARY})
        artifact.wait()
        result = {"status": "complete", "scope": SUMMARY, "run_id": run.id, "wandb_url": run.url, "artifact": artifact.qualified_name,
            "holdout_evaluated": False, "target_used_for_selection": False}
    write_json(directory/"result.json", result)
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--spec", default="configs/cross-site-screen.yaml")
    args = parser.parse_args()
    if Path.cwd().resolve() != Path(__file__).resolve().parents[1] or git_state()["dirty"]: raise SystemExit("Run committed sources from project root")
    spec, _ = verify_spec(args.spec)
    batch = Path(spec["output"])
    batch.mkdir(parents=True, exist_ok=False)
    logs = batch/"logs"
    logs.mkdir()
    state = {"status": "starting", "started_at": utc_now(), "controller_pid": os.getpid(), "controller_start_ticks": process_identity(os.getpid()),
        "active_direction": None, "jobs": {d: {"status": "queued"} for d in DIRECTIONS}}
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
        for direction in DIRECTIONS:
            wait_clean()
            while True:
                values = subprocess.check_output(["nvidia-smi", "--query-gpu=memory.free", "--format=csv,noheader,nounits"], text=True).strip().splitlines()
                if len(values) != 1: raise RuntimeError("GPU mapping changed")
                if int(values[0]) >= spec["minimum_free_gpu_mib"]: break
                state["status"] = "waiting-for-gpu-memory"
                update()
                time.sleep(20)
            wait_clean()
            with (logs/f"{direction}.log").open("a") as log:
                child = subprocess.Popen([sys.executable, "-u", "scripts/cross_site_job.py", "--spec", args.spec, "--direction", direction],
                    stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT)
                state.update(status="running", active_direction=direction)
                state["jobs"][direction].update(status="running", pid=child.pid, process_start_ticks=process_identity(child.pid))
                update()
                while child.poll() is None:
                    update()
                    time.sleep(5)
                if child.returncode: raise RuntimeError(f"Direction {direction} failed; inspect preserved log/output")
            result, _ = checked_payload(batch/"jobs"/direction, SCOPE)
            state["status"] = "verifying-cloud-restore"
            update()
            restored = restore_result(result, logs)
            state["jobs"][direction].update(status="complete", result=result, restored_payloads=restored["verified_files"])
            state["active_direction"] = None
            update()
        wait_clean()
        state["status"] = "aggregating"
        update()
        result = aggregate(args.spec)
        restore_result(result, logs)
        state.update(status="independent-verification", result=result)
        update()
        with (logs/"independent-verification.log").open("a") as log:
            subprocess.run([sys.executable, "scripts/verify_cross_site.py", "--spec", args.spec, "--output", str(batch/"verification.json")],
                stdout=log, stderr=subprocess.STDOUT, check=True)
        state.update(status="complete", completed_at=utc_now())
        update()
    except BaseException as error:
        state.update(status="failed", error_type=type(error).__name__, error=str(error), failed_at=utc_now())
        update()
        raise


if __name__ == "__main__": main()
