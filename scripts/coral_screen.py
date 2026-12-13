"""Preflight, detach and independently verify one bounded CORAL UDA job."""
import argparse
import fcntl
import io
import json
import os
from pathlib import Path
import subprocess
import sys
import time

for key in ["OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"]:
    os.environ[key] = "4"
sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"src"))
import numpy as np
import pandas as pd
import torch

from dental_age.backbone_study import atomic_json, checked_payload
from dental_age.backbones import StandardizedHuber
from dental_age.convnext_lr import grouped_optimizer
from dental_age.cross_site import SCOPE as SOURCE_SCOPE, partitions, split_audit
from dental_age.coral import SCOPE, adaptation_partition, adaptation_audit
from dental_age.coral_training import initialize, train_direction
from dental_age.data import load_development
from dental_age.coral_screen import PREFLIGHT, SPEC, SUMMARY, paired_comparison, resolved_config, scientific_changes, verify_spec
from dental_age.provenance import file_hash, git_state, utc_now, write_json
from dental_age.provenance import environment
from dental_age.style_augmentation import StyleDataset
from dental_age.coral_validation import gpu_check, numerical_audit
from dental_age.tracking import log_files, start_run
from dental_age.training import seed_everything
from run_backbone_study import process_identity, restore_result


def preflight(path):
    spec, _, control = verify_spec(path,False)
    recipe=resolved_config(path,False)
    output=Path("runs/coral-screen-preflight-v1")
    output.mkdir(parents=True,exist_ok=False)
    torch.set_num_threads(4)
    device=torch.device("cuda",torch.cuda.current_device())
    torch.cuda.set_per_process_memory_fraction(.2,device)
    if torch.cuda.mem_get_info()[0]<12*1024**3: raise RuntimeError("Wait for 12 GiB GPU memory")
    frame,root,_=load_development(recipe["data"]["prepared_dir"])
    train,_,_=partitions(frame,spec["direction"])
    adaptation=adaptation_partition(frame)
    audit=adaptation_audit(frame,adaptation)
    numerical=numerical_audit()
    dataset=StyleDataset(train,root,"dualview_320",True,recipe["image"]["style"],recipe["seed"],1)
    config={"seed":spec["seed"],"scope":PREFLIGHT,"spec":spec,
        "tracking":{**recipe["tracking"],"group":"coral-screen-preflight-v1"}}
    expected=json.loads((Path(spec["control"]["directory"])/"provenance.json").read_text())
    checks=[]
    with start_run(config,output,"technical-preflight","coral-screen-preflight-v1") as run:
        for batch_size in spec["preflight_batches"]:
            seed_everything(spec["seed"],True)
            items=[dataset[i] for i in range(batch_size)]
            images=torch.stack([r["image"] for r in items]).to(device)
            ages=torch.stack([r["age"] for r in items]).to(device)
            check,stats,fingerprint=gpu_check(recipe,train,adaptation,root,images,ages,device)
            assert stats==expected["target_standardization"] and fingerprint==expected["initialization_backbone_sha256"]
            checks.append(check)
            print(json.dumps(check),flush=True)
            del images,ages,items
            torch.cuda.empty_cache()
        proof={"all_passed":True,"created_at":utc_now(),"git":git_state(),"environment":environment(),
            "source_sha256":spec["source_sha256"],"manifest_sha256":expected["manifest_sha256"],"seed":spec["seed"],
            "initialization_backbone_sha256":fingerprint,"source_training_standardization":stats,
            "scientific_changes":scientific_changes(control,recipe),"checks":checks,"numerical_audit":numerical,
            "adaptation_audit":audit,"no_target_evaluation_inference_or_selection":True,
            "holdout_evaluated":False,"technical_weights_discarded":True}
        write_json(output/"preflight.json",proof)
        write_json(output/"split-audit.json",split_audit(frame)[spec["direction"]])
        write_json(output/"config.json",config)
        write_json(output/"adaptation-audit.json",audit)
        names=["preflight.json","split-audit.json","config.json","adaptation-audit.json"]
        write_json(output/"checksums.json",{name:file_hash(output/name) for name in names})
        artifact=log_files(run,"coral-screen-preflight-v1","cross-validation",
            [output/name for name in names+["checksums.json"]],metadata={"scope":PREFLIGHT})
        artifact.wait()
        result={"status":"complete","scope":PREFLIGHT,"run_id":run.id,"wandb_url":run.url,
            "artifact":artifact.qualified_name,"holdout_evaluated":False}
    write_json(output/"result.json",result)
    restore_result(result,output)
    print(json.dumps(result),flush=True)


def aggregate(path):
    spec, _, control = verify_spec(path)
    batch = Path(spec["output"])
    output = batch/"aggregate"
    output.mkdir(exist_ok=False)
    candidate, _ = checked_payload(batch/"model", SCOPE)
    old, _ = checked_payload(spec["control"]["directory"], SOURCE_SCOPE)
    raw, _ = checked_payload(spec["raw_reference"]["directory"], SOURCE_SCOPE)
    comparison = {"scientific_changes": scientific_changes(control, resolved_config(path)),
        "metrics": {"control": old["metrics"], "candidate": candidate["metrics"], "raw_reference": raw["metrics"]},
        "paired_comparisons": []}
    for role, filename in [("source_validation", "source-validation-predictions.csv"), ("target", "target-predictions.csv")]:
        new = pd.read_csv(batch/"model"/filename)
        for reference, key in [("style","control"),("raw","raw_reference")]:
            prior = pd.read_csv(Path(spec[key]["directory"])/filename)
            if new.sample_id.tolist() != prior.sample_id.tolist():
                raise ValueError("Reference/candidate evaluation membership differs")
            comparison["paired_comparisons"].extend(paired_comparison(new,new.prediction,prior.prediction,role,reference))
    config = {"seed": spec["seed"], "scope": SUMMARY, "spec": spec, "tracking": resolved_config(path)["tracking"]}
    with start_run(config, output, "cross-site-coral-summary", spec["name"]+"-summary") as run:
        for result in [old, raw, candidate]: run.use_artifact(result["artifact"])
        write_json(output/"config.json", config)
        write_json(output/"provenance.json", {"git": git_state(), "environment": environment(), "created_at": utc_now(),
            "source_sha256": spec["source_sha256"], "spec_sha256": file_hash(path)})
        write_json(output/"comparison.json", comparison)
        write_json(output/"input-results.json", {"control": old, "candidate": candidate, "raw_reference": raw})
        names = ["config.json", "provenance.json", "comparison.json", "input-results.json"]
        write_json(output/"checksums.json", {name:file_hash(output/name) for name in names})
        artifact = log_files(run, spec["name"]+"-summary", "cross-validation",
            [output/name for name in names+["checksums.json"]], metadata={"scope": SUMMARY})
        artifact.wait()
        run.summary.update({"source_validation_mae": candidate["metrics"]["source_validation"]["model"]["mae"],
                            "target_mae": candidate["metrics"]["target"]["model"]["mae"]})
        result = {"status": "complete", "scope": SUMMARY, "run_id": run.id, "wandb_url": run.url,
                  "artifact": artifact.qualified_name, "holdout_evaluated": False, "target_used_for_selection": False, "target_labels_used_for_training":False,
                  "target_adaptation_images_used_for_training":True,"target_evaluation_used_for_training":False}
    write_json(output/"result.json", result)
    return result


def controller(path):
    spec, _, _ = verify_spec(path)
    batch = Path(spec["output"])
    batch.mkdir(parents=True, exist_ok=False)
    logs = batch/"logs"
    logs.mkdir()
    state = {"status": "starting", "started_at": utc_now(), "controller_pid": os.getpid(),
             "controller_start_ticks": process_identity(os.getpid()), "launch_git": git_state()}
    def update(status):
        state.update(status=status, updated_at=utc_now())
        atomic_json(batch/"status.json", state)
    def wait_clean():
        while git_state()["dirty"]:
            update("waiting-for-clean-git")
            time.sleep(5)
        verify_spec(path)
    update("starting")
    try:
        while True:
            values = subprocess.check_output(["nvidia-smi", "--query-gpu=memory.free", "--format=csv,noheader,nounits"], text=True).splitlines()
            if len(values) != 1: raise RuntimeError("GPU mapping changed")
            if int(values[0]) >= spec["minimum_free_gpu_mib"]: break
            update("waiting-for-gpu-memory")
            time.sleep(20)
        wait_clean()
        with (logs/"training.log").open("a") as log:
            child = subprocess.Popen([sys.executable, "-u", __file__, "job", "--spec", path],
                stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT)
            state.update(worker_pid=child.pid, worker_start_ticks=process_identity(child.pid))
            while child.poll() is None:
                update("running")
                time.sleep(5)
            if child.returncode: raise RuntimeError("CORAL training failed; inspect preserved logs")
        result, _ = checked_payload(batch/"model", SCOPE)
        state["model_result"] = result
        update("restoring-model")
        restore_result(result, logs)
        wait_clean()
        update("aggregating")
        result = aggregate(path)
        restore_result(result, logs)
        state["result"] = result
        update("independent-verification")
        with (logs/"verification.log").open("a") as log:
            subprocess.run([sys.executable, "scripts/verify_coral_screen.py", "--spec", path],
                stdout=log, stderr=subprocess.STDOUT, check=True)
        state["completed_at"] = utc_now()
        update("complete")
    except BaseException as error:
        state.update(error_type=type(error).__name__, error=str(error), failed_at=utc_now())
        update("failed")
        raise


def launch(path):
    spec, _, _ = verify_spec(path)
    lock = Path("artifacts/coral-screen-launch.lock").open("a")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    receipt = Path("artifacts/coral-screen-launch.json")
    if receipt.exists() or Path(spec["output"]).exists():
        raise ValueError("Existing CORAL job; inspect status instead of relaunching")
    log_path = Path("artifacts/coral-screen-controller.log")
    with log_path.open("a") as log:
        child = subprocess.Popen([sys.executable, "-u", __file__, "controller", "--spec", path],
            stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT, start_new_session=True, close_fds=True)
    record = {"launched_at": utc_now(), "pid": child.pid, "start_ticks": process_identity(child.pid),
              "git": git_state(), "spec": path, "output": spec["output"], "log": str(log_path), "new_training_jobs": 1}
    atomic_json(receipt, record)
    time.sleep(1)
    if child.poll() is not None: raise RuntimeError("Controller exited; inspect durable log")
    print(json.dumps(record, indent=2))


def status(path):
    from dental_age.data import load_config
    spec = load_config(path)
    batch = Path(spec["output"])
    state = json.loads((batch/"status.json").read_text())
    state["controller_alive"] = process_identity(state["controller_pid"]) == state["controller_start_ticks"]
    if "worker_pid" in state:
        state["worker_alive"] = process_identity(state["worker_pid"]) == state["worker_start_ticks"]
    for name in ["history.csv", "wandb-run.json"]:
        try:
            if name.endswith(".csv"):
                last = pd.read_csv(batch/"model"/name).iloc[-1]
                state["latest_epoch"] = {k:float(last[k]) for k in ["epoch", "mae", "prediction_std", "optimizer_updates", "amp_skips", "seconds"]}
            else: state["wandb"] = json.loads((batch/"model"/name).read_text())
        except (FileNotFoundError, pd.errors.EmptyDataError, pd.errors.ParserError, IndexError): pass
    print(json.dumps(state, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("command", choices=["preflight", "launch", "controller", "job", "status"])
    parser.add_argument("--spec", default=SPEC)
    args = parser.parse_args()
    if Path.cwd().resolve() != Path(__file__).resolve().parents[1]: raise SystemExit("Run from project root")
    if args.command != "status" and git_state()["dirty"]: raise SystemExit("Use clean committed sources")
    if args.command == "job":
        spec, _, _ = verify_spec(args.spec)
        train_direction(resolved_config(args.spec), Path(spec["output"])/"model")
    else:
        globals()[args.command](args.spec)
