"""Preflight, detach and verify one source-only intensity-normalization arm."""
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
from dental_age.cross_site import SCOPE, partitions, split_audit
from dental_age.normalization_training import initialize, train_direction
from dental_age.data import load_development
from dental_age.normalization_screen import PREFLIGHT, SPEC, SUMMARY, paired_comparison, recovery, resolved_config, scientific_changes, verify_spec
from dental_age.provenance import file_hash, git_state, utc_now, write_json
from dental_age.intensity_normalization import NormalizedDataset, environment
from dental_age.normalization_validation import preprocessing_audit
from dental_age.tracking import log_files, start_run
from dental_age.training import seed_everything
from run_backbone_study import process_identity, restore_result


def preflight(path):
    spec, _, control = verify_spec(path, False)
    recipe = resolved_config(path, False)
    output = Path("runs/normalization-screen-preflight-v1")
    output.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(4)
    device = torch.device("cuda", torch.cuda.current_device())
    torch.cuda.set_per_process_memory_fraction(.2, device)
    if torch.cuda.mem_get_info()[0] < 12*1024**3:
        raise RuntimeError("Wait for 12 GiB GPU memory")
    frame, root, _ = load_development(recipe["data"]["prepared_dir"])
    train, _, _ = partitions(frame, spec["direction"])
    dataset = NormalizedDataset(train, root, "dualview_320", True, recipe["image"]["intensity"])
    audit = preprocessing_audit(frame, root, recipe)
    config = {"seed": spec["seed"], "scope": PREFLIGHT, "spec": spec,
              "tracking": {**recipe["tracking"], "group": "normalization-screen-preflight-v1"}}
    expected = json.loads((Path(spec["control"]["directory"])/"provenance.json").read_text())
    checks = []
    with start_run(config, output, "technical-preflight", "normalization-screen-preflight-v1") as run:
        for batch_size in spec["preflight_batches"]:
            seed_everything(spec["seed"], True)
            model, stats, fingerprint = initialize(recipe, train, device)
            assert fingerprint == expected["initialization_backbone_sha256"] and stats == expected["target_standardization"]
            items = [dataset[i] for i in range(batch_size)]
            images, ages = torch.stack([r["image"] for r in items]).to(device), torch.stack([r["age"] for r in items]).to(device)
            model.eval()
            with torch.no_grad():
                assert torch.equal(model(images), torch.full((batch_size,), float(model.age_mean), device=device))
            optimizer = grouped_optimizer(model, recipe["training"])
            assert [g["lr"] for g in optimizer.param_groups] == [3e-6, 2e-4]
            scaler = torch.cuda.amp.GradScaler(enabled=True, init_scale=65536.)
            criterion = StandardizedHuber(stats["std"], 5.)
            before = {n: p.detach().clone() for n,p in model.named_parameters()}
            torch.cuda.reset_peak_memory_stats(device)
            updates, skips = 0, 0
            model.train()
            for _ in range(12):
                optimizer.zero_grad(set_to_none=True)
                with torch.autocast(device_type="cuda", dtype=torch.float16):
                    loss = criterion(model(images), ages)
                assert torch.isfinite(loss)
                scaler.scale(loss).backward()
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 5.)
                scale = scaler.get_scale()
                scaler.step(optimizer)
                scaler.update()
                if scaler.get_scale() < scale: skips += 1
                else: updates += 1
                if updates >= 2: break
            assert updates >= 2 and all(torch.isfinite(p).all() for p in model.parameters())
            assert all(any(not torch.equal(before[n], p) for n,p in model.named_parameters() if n.startswith(prefix))
                       for prefix in ["backbone.", "head."])
            model.eval()
            with torch.no_grad(): reference = model(images[:1]).clone()
            buffer = io.BytesIO()
            torch.save({n:t.detach().cpu() for n,t in model.state_dict().items()}, buffer)
            buffer.seek(0)
            model.load_state_dict(torch.load(buffer, map_location="cpu"), strict=True)
            with torch.no_grad(): assert torch.equal(reference, model(images[:1]))
            checks.append({"batch_size": batch_size, "successful_updates": updates, "amp_skips": skips,
                "both_parameter_groups_changed": True, "zero_head_predicts_source_mean": True,
                "serialized_replay_bitwise_equal": True, "peak_allocated_bytes": torch.cuda.max_memory_allocated(device)})
            print(json.dumps(checks[-1]), flush=True)
            del model, optimizer, scaler, criterion, before, images, ages, loss, items, reference, buffer
            torch.cuda.empty_cache()
        proof = {"all_passed": True, "created_at": utc_now(), "git": git_state(), "environment": environment(),
            "source_sha256": spec["source_sha256"], "manifest_sha256": expected["manifest_sha256"], "seed": spec["seed"],
            "initialization_backbone_sha256": fingerprint, "source_training_standardization": stats,
            "scientific_changes": scientific_changes(control, recipe), "checks": checks, "preprocessing_audit": audit,
            "no_target_inference_or_selection": True, "holdout_evaluated": False, "technical_weights_discarded": True}
        write_json(output/"preflight.json", proof)
        write_json(output/"split-audit.json", split_audit(frame)[spec["direction"]])
        write_json(output/"config.json", config)
        write_json(output/"preprocessing-audit.json", audit)
        names = ["preflight.json", "split-audit.json", "config.json", "preprocessing-audit.json"]
        write_json(output/"checksums.json", {name:file_hash(output/name) for name in names})
        artifact = log_files(run, "normalization-screen-preflight-v1", "cross-validation",
            [output/name for name in names+["checksums.json"]], metadata={"scope": PREFLIGHT})
        artifact.wait()
        result = {"status": "complete", "scope": PREFLIGHT, "run_id": run.id, "wandb_url": run.url,
                  "artifact": artifact.qualified_name, "holdout_evaluated": False}
    write_json(output/"result.json", result)
    restore_result(result, output)
    print(json.dumps(result), flush=True)


def aggregate(path):
    spec, _, control = verify_spec(path)
    batch = Path(spec["output"])
    output = batch/"aggregate"
    output.mkdir(exist_ok=False)
    candidate, _ = checked_payload(batch/"model", SCOPE)
    old, _ = checked_payload(spec["control"]["directory"], SCOPE)
    style, _ = checked_payload(spec["style_reference"]["directory"], SCOPE)
    comparison = {"scientific_changes": scientific_changes(control, resolved_config(path)),
        "metrics": {"control": old["metrics"], "candidate": candidate["metrics"], "style_reference": style["metrics"]},
        "source_recovery": recovery(spec, candidate["metrics"]["source_validation"]), "paired_comparisons": []}
    for role, filename in [("source_validation", "source-validation-predictions.csv"), ("target", "target-predictions.csv")]:
        new = pd.read_csv(batch/"model"/filename)
        for reference, key in [("raw","control"),("style","style_reference")]:
            prior = pd.read_csv(Path(spec[key]["directory"])/filename)
            if new.sample_id.tolist() != prior.sample_id.tolist():
                raise ValueError("Reference/candidate evaluation membership differs")
            comparison["paired_comparisons"].extend(paired_comparison(new,new.prediction,prior.prediction,role,reference))
    config = {"seed": spec["seed"], "scope": SUMMARY, "spec": spec, "tracking": resolved_config(path)["tracking"]}
    with start_run(config, output, "source-only-normalization-summary", spec["name"]+"-summary") as run:
        for result in [old, style, candidate]: run.use_artifact(result["artifact"])
        write_json(output/"config.json", config)
        write_json(output/"provenance.json", {"git": git_state(), "environment": environment(), "created_at": utc_now(),
            "source_sha256": spec["source_sha256"], "spec_sha256": file_hash(path)})
        write_json(output/"comparison.json", comparison)
        write_json(output/"input-results.json", {"control": old, "candidate": candidate, "style_reference": style})
        names = ["config.json", "provenance.json", "comparison.json", "input-results.json"]
        write_json(output/"checksums.json", {name:file_hash(output/name) for name in names})
        artifact = log_files(run, spec["name"]+"-summary", "cross-validation",
            [output/name for name in names+["checksums.json"]], metadata={"scope": SUMMARY})
        artifact.wait()
        run.summary.update(comparison["source_recovery"])
        run.summary.update({"source_validation_mae": candidate["metrics"]["source_validation"]["model"]["mae"],
                            "target_mae": candidate["metrics"]["target"]["model"]["mae"]})
        result = {"status": "complete", "scope": SUMMARY, "run_id": run.id, "wandb_url": run.url,
                  "artifact": artifact.qualified_name, "holdout_evaluated": False, "target_used_for_selection": False}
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
            if child.returncode: raise RuntimeError("Normalization training failed; inspect preserved logs")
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
            subprocess.run([sys.executable, "scripts/verify_normalization_screen.py", "--spec", path],
                stdout=log, stderr=subprocess.STDOUT, check=True)
        state["completed_at"] = utc_now()
        update("complete")
    except BaseException as error:
        state.update(error_type=type(error).__name__, error=str(error), failed_at=utc_now())
        update("failed")
        raise


def launch(path):
    spec, _, _ = verify_spec(path)
    lock = Path("artifacts/normalization-screen-launch.lock").open("a")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    receipt = Path("artifacts/normalization-screen-launch.json")
    if receipt.exists() or Path(spec["output"]).exists():
        raise ValueError("Existing normalization job; inspect status instead of relaunching")
    log_path = Path("artifacts/normalization-screen-controller.log")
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
