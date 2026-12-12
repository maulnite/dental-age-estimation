"""Technical checkpoint replay, batch 2/8/16 updates and actual shared-branch CAM."""
import argparse
import json
import io
import os
from pathlib import Path
import subprocess
import sys

for key in ["OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"]: os.environ[key] = "4"
sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"src"))
import numpy as np
import pandas as pd
import torch
from dental_age.backbones import StandardizedHuber
from dental_age.convnext_lr import grouped_optimizer
from dental_age.data import load_config, load_development
from dental_age.dual_gradcam import gradcam
from dental_age.provenance import environment, file_hash, git_state, utc_now, write_json
from dental_age.tail_specialization import ARMS, resolved_config, sampler_weights, verify_spec
from dental_age.tail_training import evaluate, initialize, loaders
from dental_age.tracking import log_files, start_run
from dental_age.training import seed_everything


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--spec", default="configs/tail-screen.yaml")
    args = parser.parse_args()
    if Path.cwd().resolve() != Path(__file__).resolve().parents[1] or git_state()["dirty"]:
        raise SystemExit("Preflight committed sources from project root")
    spec, _ = verify_spec(args.spec, require_preflight=False)
    output = Path("runs/tail-screen-preflight-v1")
    output.mkdir(parents=True, exist_ok=False)
    config = resolved_config(args.spec, ARMS[0], require_preflight=False)
    config["tracking"]["group"] = "tail-screen-preflight-v1"
    torch.set_num_threads(4)
    device = torch.device("cuda", torch.cuda.current_device())
    torch.cuda.set_per_process_memory_fraction(.2, device)
    if torch.cuda.mem_get_info()[0] < 12*1024**3: raise SystemExit("GPU busy; inspect before preflight")
    manifest, root, _ = load_development(config["data"]["prepared_dir"])
    train, val = manifest.loc[manifest.cv_fold != 0].copy(), manifest.loc[manifest.cv_fold == 0].copy()
    train_ds, _, val_loader = loaders(config, train, val, root)
    original = pd.read_csv(Path(spec["base"]["directory"])/"validation_predictions.csv").set_index("sample_id")
    with start_run(config, output, "technical-preflight", "tail-screen-preflight-v1") as run:
        run.use_artifact(spec["base"]["artifact"], type="model")
        checks = []
        for batch_size in [2, 8, 16]:
            seed_everything(20260903, True)
            model, standardization, base_hash = initialize(config, device)
            if batch_size == 2:
                replay, _ = evaluate(model, val, val_loader, device, True)
                error = float(np.max(np.abs(replay.prediction.to_numpy()-original.loc[replay.sample_id, "prediction"].to_numpy())))
                assert error <= 1e-6
                x = torch.stack([train_ds[0]["image"]]).to(device)
                model.eval()
                expected = float(model(x)[0].detach().cpu())
                value, maps = gradcam(model, x)
                assert value == expected and len(maps) == 2 and all(np.isfinite(m).all() for m in maps)
            torch.cuda.reset_peak_memory_stats(device)
            pairs = [train_ds[i] for i in range(batch_size)]
            x = torch.stack([row["image"] for row in pairs]).to(device)
            y = torch.stack([row["age"] for row in pairs]).to(device)
            optimizer = grouped_optimizer(model, config["training"])
            scaler = torch.cuda.amp.GradScaler(enabled=True, init_scale=65536.)
            criterion = StandardizedHuber(standardization["std"], 5.)
            before = {name: p.detach().clone() for name, p in model.named_parameters()}
            model.train()
            updates, skips = 0, 0
            for _ in range(10):
                optimizer.zero_grad(set_to_none=True)
                with torch.autocast(device_type="cuda", dtype=torch.float16): loss = criterion(model(x), y)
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
            changed = {prefix: any(not torch.equal(before[name], p) for name, p in model.named_parameters() if name.startswith(prefix))
                for prefix in ["backbone.", "head."]}
            assert all(changed.values())
            if batch_size == 16:
                model.eval()
                with torch.no_grad(): reference = model(x[:1]).detach().clone()
                buffer = io.BytesIO()
                torch.save({k: t.detach().cpu() for k, t in model.state_dict().items()}, buffer)
                buffer.seek(0)
                model.load_state_dict(torch.load(buffer, map_location="cpu"), strict=True)
                with torch.no_grad(): assert torch.equal(reference, model(x[:1]))
                del buffer, reference
            checks.append({"batch_size": batch_size, "successful_updates": updates, "amp_skips": skips,
                "both_parameter_groups_changed": True, "peak_allocated_bytes": torch.cuda.max_memory_allocated(device)})
            del before, model, optimizer, scaler, criterion, x, y, loss, pairs
            torch.cuda.empty_cache()
        for arm in ARMS:
            weights = sampler_weights(train.age_years, arm)
            assert len(weights) == len(train) and np.isfinite(weights).all() and (weights > 0).all()
        proof = {"created_at": utc_now(), "all_passed": True, "git": git_state(), "environment": environment(),
            "source_sha256": spec["source_sha256"], "base_best_sha256": base_hash, "seed": 20260903,
            "physical_batch_checks": checks, "original_base_prediction_replay_max_abs_error": error,
            "actual_shared_branch_cam_forward_equal": True, "no_scientific_candidate_or_new_validation_ranking": True}
        proof["serialized_new_weight_replay_bitwise_equal"] = True
        write_json(output/"preflight.json", proof)
        write_json(output/"config.json", config)
        write_json(output/"checksums.json", {name: file_hash(output/name) for name in ["preflight.json", "config.json"]})
        artifact = log_files(run, "tail-screen-preflight-v1", "cross-validation", [output/n for n in ["preflight.json", "config.json", "checksums.json"]], metadata={"scope": "technical-preflight"})
        artifact.wait()
        result = {"status": "complete", "scope": "technical-preflight", "run_id": run.id,
            "wandb_url": run.url, "artifact": artifact.qualified_name, "holdout_evaluated": False}
    write_json(output/"result.json", result)
    with (output/"restore.log").open("a") as log:
        subprocess.run([sys.executable, "scripts/restore_run.py", result["run_id"]], stdout=log, stderr=subprocess.STDOUT, check=True)
    print(json.dumps({"result": result, "proof": proof}, indent=2))


if __name__ == "__main__": main()
