"""Real-batch GPU/restore checks and baseline computation parity, never a score."""
import argparse
import ast
import json
from pathlib import Path
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from dental_age.backbones import REGISTRY, DIAGNOSTIC_MODELS, build_backbone, StandardizedHuber
from dental_age.data import load_config, load_development
from dental_age.pixel_cache import PixelCache
from dental_age.provenance import environment, file_hash, git_state, utc_now, write_json
from dental_age.tracking import log_files, start_run
from dental_age.training import build_model, DentalDataset, transforms, seed_everything


def epoch_loop(path):
    tree = ast.parse(Path(path).read_text())
    return ast.dump(next(n for n in ast.walk(tree) if isinstance(n, ast.For) and isinstance(n.target, ast.Name) and n.target.id == "epoch"), include_attributes=False)


def main():
    import torch
    from torch import nn
    parser = argparse.ArgumentParser()
    parser.add_argument("--weights", default="configs/backbone-weights.json")
    args = parser.parse_args()
    if git_state()["dirty"]:
        raise SystemExit("Commit implementation before the online preflight")
    directory = Path("artifacts/backbone-preflight/verified")
    directory.mkdir(parents=True, exist_ok=False)
    baseline = load_config("configs/baseline.yaml")
    policy = load_config("configs/comparison-policy.yaml")
    config = {"tracking": {**baseline["tracking"], "group": "backbone-study-single-seed-v1"},
              "scope": "pipeline-verification-only", "seed": 20260903, "weights_sha256": file_hash(args.weights)}
    torch.set_num_threads(4)
    torch.cuda.set_per_process_memory_fraction(0.20)
    seed_everything(20260903, True)
    with start_run(config, directory, "preflight", "six-backbone-gpu-preflight") as run:
        frame, root, _ = load_development(baseline["data"]["prepared_dir"])
        train = frame.loc[frame.cv_fold != 0].copy()
        cache_spec = load_config("configs/baseline-cv-cache-execution.yaml")["pixel_cache"]
        cache = PixelCache(cache_spec, frame, baseline["image"])
        dataset = DentalDataset(train.iloc[:16], root, transforms(baseline["image"], False), cache=cache)
        x = torch.stack([dataset[i]["image"] for i in range(16)]).cuda()
        target = torch.stack([dataset[i]["age"] for i in range(16)]).cuda()
        seed_everything(20260903, True)
        torch.hub.set_dir(str(Path("artifacts/torch-cache").resolve()))
        original = build_model(baseline["model"])
        original_rng = torch.get_rng_state().clone()
        seed_everything(20260903, True)
        adapted = build_backbone("efficientnet_b0_imagenet", args.weights)
        identical_state = list(original.state_dict()) == list(adapted.state_dict()) and all(torch.equal(value, adapted.state_dict()[key]) for key, value in original.state_dict().items())
        identical_rng = torch.equal(original_rng, torch.get_rng_state())
        identical_loop = epoch_loop("src/dental_age/training.py") == epoch_loop("src/dental_age/backbone_training.py")
        if not all((identical_state, identical_rng, identical_loop)):
            raise ValueError("Baseline state/RNG/epoch computation parity failed")
        del original, adapted
        standardization = {"mean": float(train.age_years.mean()), "std": float(train.age_years.std(ddof=1))}
        cases = {}
        for family, members in (("native", list(REGISTRY)), ("diagnostic", DIAGNOSTIC_MODELS)):
            for model_id in members:
                seed_everything(20260903, True)
                torch.cuda.reset_peak_memory_stats()
                started = time.monotonic()
                z = standardization if family == "diagnostic" else None
                model = build_backbone(model_id, args.weights, age_standardization=z).cuda().train()
                print(f"Checking {family}/{model_id}", flush=True)
                optimizer = torch.optim.AdamW(model.parameters(), lr=2e-4, weight_decay=1e-4)
                scaler = torch.cuda.amp.GradScaler()
                criterion = StandardizedHuber(z["std"]) if z else nn.HuberLoss(delta=5.)
                changed = False
                for attempt in range(16):
                    optimizer.zero_grad(set_to_none=True)
                    last = list(model.parameters())[-1]
                    before = last.detach().clone()
                    with torch.autocast(device_type="cuda", dtype=torch.float16):
                        prediction = model(x).reshape(-1)
                        loss = criterion(prediction, target)
                    if not torch.isfinite(loss) or not torch.isfinite(prediction).all():
                        raise ValueError("Non-finite real-batch smoke output")
                    scaler.scale(loss).backward()
                    scaler.unscale_(optimizer)
                    nn.utils.clip_grad_norm_(model.parameters(), 5.)
                    scale = scaler.get_scale()
                    scaler.step(optimizer)
                    scaler.update()
                    if scaler.get_scale() >= scale:
                        changed = not torch.equal(before, last)
                        break
                if not changed:
                    raise ValueError("Smoke test did not produce a genuine optimizer update")
                model.eval()
                with torch.no_grad(), torch.autocast(device_type="cuda", dtype=torch.float16):
                    expected = model(x).detach().clone()
                path = directory / f"{family}-{model_id}.pt"
                torch.save({"model": model.state_dict(), "optimizer": optimizer.state_dict(), "scaler": scaler.state_dict()}, path)
                with torch.no_grad():
                    last.add_(1.)
                saved = torch.load(path, map_location="cpu")
                model.load_state_dict(saved["model"], strict=True)
                optimizer.load_state_dict(saved["optimizer"])
                scaler.load_state_dict(saved["scaler"])
                with torch.no_grad(), torch.autocast(device_type="cuda", dtype=torch.float16):
                    restored = model(x)
                if not torch.equal(expected, restored):
                    raise ValueError("Smoke checkpoint did not restore bitwise-identical predictions")
                if family == "native":
                    features = build_backbone(model_id, args.weights, feature_only=True).cuda().eval()
                    with torch.no_grad():
                        shape = list(features(x[:2]).shape)
                    if shape != [2, REGISTRY[model_id]["features"]]:
                        raise ValueError("Native feature pooling/token contract differs")
                    del features
                else:
                    shape = [2, REGISTRY[model_id]["features"]]
                record = {"model_id": model_id, "family": family, "batch_size": 16, "input_shape": list(x.shape),
                          "output_shape": list(restored.shape), "pooled_feature_shape": shape,
                          "model_parameters": sum(p.numel() for p in model.parameters()),
                          "optimizer_update_verified": True, "amp_backoffs": attempt,
                          "checkpoint_restore_bitwise_equal": True, "checkpoint_sha256": file_hash(path),
                          "attention_precision": getattr(getattr(model, "backbone", model), "attention_precision", "native baseline AMP"),
                          "peak_cuda_gib": torch.cuda.max_memory_allocated() / 1024**3,
                          "seconds": time.monotonic() - started}
                cases[f"{family}-{model_id}"] = record
                run.log({"verified_cases": len(cases), "last_peak_cuda_gib": record["peak_cuda_gib"]})
                print(json.dumps(record), flush=True)
                del model, optimizer, scaler, saved, prediction, loss, expected, restored, before, last
                torch.cuda.empty_cache()
        report = {"verified_at": utc_now(), "scope": config["scope"], "git": git_state(), "environment": environment(),
                  "weights_sha256": file_hash(args.weights), "policy_sha256": file_hash("configs/comparison-policy.yaml"),
                  "manifest_sha256": policy["data"]["manifest_sha256"], "training_seed": 20260903,
                  "baseline_initial_state_bitwise_equal": identical_state, "baseline_cpu_rng_equal": identical_rng,
                  "baseline_epoch_loop_ast_equal": identical_loop, "cases": cases,
                  "dinov3_vit_pooling": "timm default avg over patch tokens; register/CLS tokens excluded by native pooling",
                  "input_transform": "shared baseline RGB/resize/ImageNet normalization; no library default crop",
                  "wandb_url": run.url, "all_passed": True}
        write_json(directory / "report.json", report)
        write_json(directory / "checksums.json", {"report.json": file_hash(directory / "report.json")})
        artifact = log_files(run, "backbone-preflight-single-seed-v1", "pipeline-verification",
                             [directory / "report.json", directory / "checksums.json"], metadata={"scope": config["scope"]})
        artifact.wait()
        downloaded = Path(artifact.download(root=str(directory / "remote-restore")))
        if file_hash(downloaded / "report.json") != file_hash(directory / "report.json"):
            raise ValueError("Online preflight artifact restore checksum failed")
        report["remote_artifact"] = artifact.qualified_name
        report["remote_restore_sha256_match"] = True
    write_json(directory / "final-report.json", report)
    print("All ten real-batch cases, baseline parity, and remote restore passed.", flush=True)


if __name__ == "__main__":
    main()
