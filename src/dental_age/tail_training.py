"""Five matched continuation epochs; preserve every outcome and guard the final model."""
import json
from pathlib import Path
import random
import time

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, WeightedRandomSampler

from .backbones import StandardizedHuber
from .convnext_lr import grouped_optimizer, optimizer_specification
from .cross_validation import named_metrics
from .data import load_development
from .dual_gradcam import private_panels
from .provenance import environment, file_hash, git_state, utc_now, write_json
from .representation import RepresentationDataset, build_representation
from .tail_specialization import SCOPE, METADATA, choose_candidate, guardrails, sampler_weights, specialist_score
from .tracking import log_files, start_run
from .training import atomic_save, predict, seed_everything, seed_worker

PAYLOADS = ["config.json", "provenance.json", "base_predictions.csv", "base-metrics.json", "epoch-predictions.csv",
    "history.csv", "sampler-audit.json", "optimizer-specification.json", "selection.json", "validation_predictions.csv",
    "candidate_predictions.csv", "best.pt", "last.pt", "accepted.pt", "checkpoint-replay.json", "cam-summary.json"]


def initialize(config, device):
    pin = config["tail_specialization"]["initialization"]
    path = Path(pin["directory"])/"best.pt"
    source = torch.load(path, map_location="cpu")
    for key in ["seed", "validation_fold", "data", "image", "model", "representation"]:
        if config[key] != source["config"][key]: raise ValueError("Continuation changed the pretrained base recipe/membership")
    standardization = source["provenance"]["target_standardization"]
    torch.hub.set_dir("artifacts/torch-cache")
    model = build_representation(config, standardization)
    model.load_state_dict(source["model"], strict=True)
    if not all(torch.equal(t, source["model"][k]) for k, t in model.state_dict().items()): raise ValueError("Initialization is not exact base weights")
    return model.to(device), standardization, file_hash(path)


def loaders(config, train, val, root):
    settings = config["training"]
    train_ds = RepresentationDataset(train, root, "dualview_320", True)
    val_ds = RepresentationDataset(val, root, "dualview_320", False)
    val_loader = DataLoader(val_ds, batch_size=settings["batch_size"], shuffle=False, num_workers=settings["num_workers"],
        pin_memory=True, worker_init_fn=seed_worker, generator=torch.Generator().manual_seed(config["seed"]))
    return train_ds, val_ds, val_loader


def evaluate(model, val, val_loader, device, amp):
    predictions = predict(model, val_loader, device, amp)
    result = val[METADATA].merge(predictions, on="sample_id", how="left", validate="one_to_one")
    if len(result) != len(val) or not np.isfinite(result.prediction).all(): raise ValueError("Incomplete or nonfinite validation predictions")
    return result, named_metrics(result.age_years, result.prediction)


def snapshot(model, config, epoch, provenance):
    return {"model": {k: t.detach().cpu().clone() for k, t in model.state_dict().items()},
        "config": config, "epoch": epoch, "provenance": provenance}


def train_arm(config, directory):
    if git_state()["dirty"]: raise ValueError("Start continuation from clean committed sources")
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=False)
    settings, seed = config["training"], config["seed"]
    torch.set_num_threads(settings["cpu_threads"])
    seed_everything(seed, settings["deterministic"])
    device = torch.device("cuda", torch.cuda.current_device())
    torch.cuda.set_per_process_memory_fraction(settings["gpu_memory_fraction"], device)
    if torch.cuda.mem_get_info()[0] < 12*1024**3: raise RuntimeError("Wait for at least 12 GiB GPU memory")
    provenance = {"created_at": utc_now(), "git": git_state(), "environment": environment(), "scope": SCOPE,
        "source_sha256": config["research"]["source_sha256"], "seed": seed, "validation_fold": 0,
        "initialization": config["tail_specialization"]["initialization"], "optimizer_reset": True, "scaler_reset": 65536.}
    write_json(directory/"config.json", config)
    write_json(directory/"provenance.json", provenance)
    with start_run(config, directory, "tail-continuation", directory.name) as run:
        write_json(directory/"wandb-run.json", {"id": run.id, "url": run.url})
        run.use_artifact(config["tail_specialization"]["initialization"]["artifact"], type="model")
        manifest, root, _ = load_development(config["data"]["prepared_dir"])
        train, val = manifest.loc[manifest.cv_fold != 0].copy(), manifest.loc[manifest.cv_fold == 0].copy()
        if set(train.group_id)&set(val.group_id): raise ValueError("Training/validation group overlap")
        train_ds, val_ds, val_loader = loaders(config, train, val, root)
        model, standardization, base_hash = initialize(config, device)
        if standardization != {"mean": float(train.age_years.mean()), "std": float(train.age_years.std(ddof=1))}:
            raise ValueError("Target standardization is not training-only")
        base_predictions, base_metrics = evaluate(model, val, val_loader, device, settings["amp"])
        original = pd.read_csv(Path(config["tail_specialization"]["initialization"]["directory"])/"validation_predictions.csv").set_index("sample_id")
        if not np.allclose(base_predictions.prediction, original.loc[base_predictions.sample_id, "prediction"], rtol=0, atol=1e-6):
            raise ValueError("Base checkpoint does not replay original fold predictions")
        if base_metrics["mae"] > 6 or base_metrics["r2"] < .5 or base_metrics["prediction_std"] < 3:
            raise ValueError("Base sanity gate failed")
        base_predictions.to_csv(directory/"base_predictions.csv", index=False)
        write_json(directory/"base-metrics.json", base_metrics)
        provenance.update(base_best_sha256=base_hash, target_standardization=standardization,
            manifest_sha256=file_hash(Path(config["data"]["prepared_dir"])/"development.csv"), train_n=len(train), validation_n=len(val),
            model_parameters=sum(p.numel() for p in model.parameters()), base_replay_max_abs_error=float(
                np.max(np.abs(base_predictions.prediction.to_numpy()-original.loc[base_predictions.sample_id, "prediction"].to_numpy()))))
        write_json(directory/"provenance.json", provenance)
        arm = config["tail_specialization"]["arm"]
        weights = sampler_weights(train.age_years, arm)
        audit = {"arm": arm, "training_n": len(train), "minimum": float(weights.min()), "maximum": float(weights.max()),
            "effective_sample_size": float(weights.sum()**2/np.square(weights).sum()),
            "expected_45plus_mass": float(weights[train.age_years.to_numpy() >= 45].sum()/weights.sum()), "age_bins": []}
        for age_bin in train.age_bin.drop_duplicates():
            mask = train.age_bin.to_numpy() == age_bin
            audit["age_bins"].append({"age_bin": str(age_bin), "n": int(mask.sum()), "mean_weight": float(weights[mask].mean()),
                "expected_sampling_mass": float(weights[mask].sum()/weights.sum())})
        write_json(directory/"sampler-audit.json", audit)
        optimizer = grouped_optimizer(model, settings)
        write_json(directory/"optimizer-specification.json", optimizer_specification(model, optimizer))
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=5, eta_min=5e-7)
        scaler = torch.cuda.amp.GradScaler(enabled=settings["amp"], init_scale=65536.)
        criterion = StandardizedHuber(standardization["std"], 5.)
        atomic_save(directory/"best.pt", snapshot(model, config, 0, provenance))
        history, epoch_predictions, best_score = [], [], float("inf")
        for epoch in range(1, 6):
            started = time.monotonic()
            generator = torch.Generator().manual_seed(seed+epoch)
            sampler = WeightedRandomSampler(torch.as_tensor(weights, dtype=torch.double), num_samples=len(train), replacement=True, generator=generator)
            loader = DataLoader(train_ds, batch_size=16, sampler=sampler, num_workers=2, pin_memory=True,
                worker_init_fn=seed_worker, generator=generator)
            model.train()
            total_loss, seen, updates, skips = 0., 0, 0, 0
            for batch in loader:
                optimizer.zero_grad(set_to_none=True)
                x, y = batch["image"].to(device), batch["age"].to(device)
                with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=settings["amp"]):
                    loss = criterion(model(x).reshape(-1), y)
                if not torch.isfinite(loss): raise RuntimeError("Nonfinite continuation loss")
                scaler.scale(loss).backward()
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 5.)
                previous_scale = scaler.get_scale()
                scaler.step(optimizer)
                scaler.update()
                if scaler.get_scale() < previous_scale: skips += 1
                else: updates += 1
                total_loss += float(loss.detach())*len(y)
                seen += len(y)
            if not updates: raise RuntimeError("No successful optimizer update")
            scheduler.step()
            prediction, metrics = evaluate(model, val, val_loader, device, settings["amp"])
            prediction["epoch"] = epoch
            epoch_predictions.append(prediction)
            checks = guardrails(metrics, base_metrics)
            score = specialist_score(metrics)
            row = {"epoch": epoch, "train_loss": total_loss/seen, **metrics, **checks, "safe": all(checks.values()),
                "selection_score": score, "optimizer_updates": updates, "amp_skips": skips,
                "backbone_lr": optimizer.param_groups[0]["lr"], "head_lr": optimizer.param_groups[1]["lr"],
                "seconds": time.monotonic()-started}
            history.append(row)
            pd.DataFrame(history).to_csv(directory/"history.csv", index=False)
            pd.concat(epoch_predictions).to_csv(directory/"epoch-predictions.csv", index=False)
            state = snapshot(model, config, epoch, provenance)
            atomic_save(directory/"last.pt", {**state, "optimizer": optimizer.state_dict(), "scheduler": scheduler.state_dict(),
                "scaler": scaler.state_dict(), "rng_python": random.getstate(), "rng_numpy": np.random.get_state(),
                "rng_torch": torch.get_rng_state(), "rng_cuda": torch.cuda.get_rng_state_all()})
            if all(checks.values()) and score < best_score-1e-4:
                best_score = score
                atomic_save(directory/"best.pt", state)
                log_files(run, f"tail-safe-checkpoint-{run.id}", "checkpoint", [directory/"best.pt"], metadata={"epoch": epoch, "scope": SCOPE})
            if epoch == 1:
                log_files(run, f"tail-first-checkpoint-{run.id}", "checkpoint", [directory/"last.pt"], metadata={"epoch": 1, "scope": SCOPE})
            run.log(row, step=epoch)
            print(json.dumps(row), flush=True)
        decision = choose_candidate(history, base_metrics)
        write_json(directory/"selection.json", decision)
        candidate = next((f for f in epoch_predictions if int(f.epoch.iloc[0]) == decision["candidate_epoch"]), base_predictions)
        candidate.drop(columns=["epoch"], errors="ignore").to_csv(directory/"candidate_predictions.csv", index=False)
        if decision["accepted"]:
            chosen_state = torch.load(directory/"best.pt", map_location="cpu")
        else:
            chosen_state = torch.load(Path(config["tail_specialization"]["initialization"]["directory"])/"best.pt", map_location="cpu")
        model.load_state_dict(chosen_state["model"], strict=True)
        atomic_save(directory/"accepted.pt", snapshot(model, config, decision["final_epoch"], provenance))
        final_predictions, final_metrics = evaluate(model, val, val_loader, device, settings["amp"])
        expected = candidate if decision["accepted"] else base_predictions
        if not np.allclose(final_predictions.prediction, expected.prediction, rtol=0, atol=1e-6): raise ValueError("Chosen model does not replay expected predictions")
        model.load_state_dict(torch.load(directory/"accepted.pt", map_location="cpu")["model"], strict=True)
        reloaded, _ = evaluate(model, val, val_loader, device, settings["amp"])
        if not np.array_equal(reloaded.prediction, final_predictions.prediction): raise ValueError("Serialized accepted checkpoint replay differs")
        final_predictions.to_csv(directory/"validation_predictions.csv", index=False)
        write_json(directory/"checkpoint-replay.json", {"all_passed": True, "accepted_epoch": decision["final_epoch"],
            "serialized_replay_bitwise_equal": True, "original_base_replay_max_abs_error": provenance["base_replay_max_abs_error"]})
        import os
        os.environ["MPLCONFIGDIR"] = str(Path("artifacts/matplotlib-config").resolve())
        cams = private_panels(model, val_ds, val, device, directory/"private-cam", model_fold=0)
        write_json(directory/"cam-summary.json", {"selection": "two_sha256_ranked_cases_per_observed_age_bin_without_error_selection",
            "model_fold": 0, "accepted_epoch": decision["final_epoch"], "branches": cams,
            "images_private_only": True, "scope": "qualitative_association_not_anatomical_or_causal_proof"})
        run.summary.update({**{f"final/{k}": v for k, v in final_metrics.items() if v is not None},
            "accepted_specialist": decision["accepted"], "candidate_epoch": decision["candidate_epoch"], "holdout_evaluated": False})
        write_json(directory/"checksums.json", {name: file_hash(directory/name) for name in PAYLOADS})
        artifact = log_files(run, f"server-{config['name']}-{run.id}", "model", [directory/n for n in PAYLOADS+["checksums.json"]], metadata={"scope": SCOPE})
        artifact.wait()
        result = {"status": "complete", "scope": SCOPE, "arm": arm, "run_id": run.id, "wandb_url": run.url,
            "artifact": artifact.qualified_name, "holdout_evaluated": False, "metrics": final_metrics, "selection": decision}
    write_json(directory/"result.json", result)
    return result
