"""Audit frozen source roles and verify source-only initialization/update/export."""
import argparse
import io
import json
import os
from pathlib import Path
import subprocess
import sys

for key in ["OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"]: os.environ[key] = "4"
sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"src"))
import torch
from dental_age.backbones import StandardizedHuber
from dental_age.convnext_lr import grouped_optimizer
from dental_age.cross_site import DIRECTIONS, partitions, resolved_config, split_audit, verify_spec
from dental_age.cross_site_training import initialize
from dental_age.data import load_development
from dental_age.provenance import environment, file_hash, git_state, utc_now, write_json
from dental_age.representation import RepresentationDataset
from dental_age.tracking import log_files, start_run
from dental_age.training import seed_everything


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--spec", default="configs/cross-site-screen.yaml")
    args = parser.parse_args()
    if Path.cwd().resolve() != Path(__file__).resolve().parents[1] or git_state()["dirty"]:
        raise SystemExit("Preflight committed sources from project root")
    spec, template = verify_spec(args.spec, False)
    output = Path("runs/cross-site-preflight-v1")
    output.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(4)
    device = torch.device("cuda", torch.cuda.current_device())
    torch.cuda.set_per_process_memory_fraction(.2, device)
    if torch.cuda.mem_get_info()[0] < 12*1024**3: raise SystemExit("GPU busy; inspect resources")
    frame, root, _ = load_development(template["data"]["prepared_dir"])
    audit = split_audit(frame)
    config = {"seed": 20260903, "scope": "source-only-cross-site-preflight", "spec": spec,
        "tracking": {**template["tracking"], "group": "cross-site-preflight-v1"}}
    with start_run(config, output, "technical-preflight", "cross-site-preflight-v1") as run:
        checks, initial = [], {}
        for direction in DIRECTIONS:
            recipe = resolved_config(args.spec, direction, False)
            train, _, _ = partitions(frame, direction)
            dataset = RepresentationDataset(train, root, "dualview_320", True)
            for batch_size in [2, 8, 16]:
                seed_everything(20260903, True)
                model, standardization, fingerprint = initialize(recipe, train, device)
                initial[direction] = fingerprint
                model.eval()
                pairs = [dataset[i] for i in range(batch_size)]
                images = torch.stack([r["image"] for r in pairs]).to(device)
                ages = torch.stack([r["age"] for r in pairs]).to(device)
                with torch.no_grad():
                    expected = torch.full((batch_size,), float(model.age_mean), device=device)
                    assert torch.equal(model(images), expected)
                torch.cuda.reset_peak_memory_stats(device)
                optimizer = grouped_optimizer(model, recipe["training"])
                scaler = torch.cuda.amp.GradScaler(enabled=True, init_scale=65536.)
                criterion = StandardizedHuber(standardization["std"], 5.)
                before = {n: p.detach().clone() for n, p in model.named_parameters()}
                model.train()
                updates, skips = 0, 0
                for _ in range(12):
                    optimizer.zero_grad(set_to_none=True)
                    with torch.autocast(device_type="cuda", dtype=torch.float16): loss = criterion(model(images), ages)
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
                for prefix in ["backbone.", "head."]:
                    assert any(not torch.equal(before[n], p) for n, p in model.named_parameters() if n.startswith(prefix))
                model.eval()
                with torch.no_grad(): reference = model(images[:1]).detach().clone()
                buffer = io.BytesIO()
                torch.save({n: t.detach().cpu() for n, t in model.state_dict().items()}, buffer)
                buffer.seek(0)
                model.load_state_dict(torch.load(buffer, map_location="cpu"), strict=True)
                with torch.no_grad(): assert torch.equal(reference, model(images[:1]))
                checks.append({"direction": direction, "batch_size": batch_size, "source_training_standardization": standardization,
                    "successful_updates": updates, "amp_skips": skips, "both_parameter_groups_changed": True,
                    "zero_head_predicts_source_training_mean": True, "serialized_replay_bitwise_equal": True,
                    "peak_allocated_bytes": torch.cuda.max_memory_allocated(device)})
                print(json.dumps(checks[-1]), flush=True)
                del model, before, optimizer, scaler, criterion, images, ages, loss, reference, buffer, pairs
                torch.cuda.empty_cache()
        assert len(set(initial.values())) == 1
        proof = {"all_passed": True, "created_at": utc_now(), "git": git_state(), "environment": environment(),
            "source_sha256": spec["source_sha256"], "manifest_sha256": spec["manifest_sha256"], "seed": 20260903,
            "split_audit": audit, "checks": checks, "initialization_backbone_sha256": initial,
            "no_target_inference_or_candidate_selection": True, "holdout_evaluated": False}
        write_json(output/"preflight.json", proof)
        write_json(output/"split-audit.json", audit)
        write_json(output/"config.json", config)
        names = ["preflight.json", "split-audit.json", "config.json"]
        write_json(output/"checksums.json", {n: file_hash(output/n) for n in names})
        artifact = log_files(run, "cross-site-preflight-v1", "cross-validation", [output/n for n in names+["checksums.json"]],
            metadata={"scope": "source-only-cross-site-preflight"})
        artifact.wait()
        result = {"status": "complete", "scope": "source-only-cross-site-preflight", "run_id": run.id,
            "wandb_url": run.url, "artifact": artifact.qualified_name, "holdout_evaluated": False}
    write_json(output/"result.json", result)
    with (output/"restore.log").open("a") as log:
        subprocess.run([sys.executable, "scripts/restore_run.py", result["run_id"]], stdout=log, stderr=subprocess.STDOUT, check=True)
    print(json.dumps(result, indent=2))


if __name__ == "__main__": main()
