"""Separate LR-family trainer; inherited diagnostic computation, explicit two-group optimizer."""
import copy
import json
import random
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.utils.data import DataLoader, WeightedRandomSampler
from .training import seed_everything, seed_worker, transforms, DentalDataset, lds_weights, atomic_save, predict
from .backbones import build_backbone, weight_record, StandardizedHuber
from .data import load_development
from .metrics import regression_metrics, subgroup_metrics
from .provenance import environment, file_hash, git_state, utc_now, write_json
from .tracking import log_files, start_run
from .convnext_lr import SCOPE, grouped_optimizer, optimizer_specification

def train_model(config, directory, smoke=False):
    config = copy.deepcopy(config)
    if config["data"].get("manifest") != "development.csv":
        raise ValueError("Training accepts only the development manifest")
    fold = int(config["validation_fold"])
    if fold not in range(5):
        raise ValueError("Validation fold must be 0..4")
    family = config["model"]["family"]
    config["scope"] = "smoke-only" if smoke else SCOPE
    if smoke:
        config["training"].update(epochs=1, batch_size=2, num_workers=0, amp_init_scale=128.0)
    settings = config["training"]
    seed = int(config["seed"])
    torch.set_num_threads(settings.get("cpu_threads", 4))
    seed_everything(seed, settings["deterministic"])
    device = torch.device(settings["device"])
    if device.type == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA requested but unavailable")
        if device.index is None:
            device = torch.device("cuda", torch.cuda.current_device())
        torch.cuda.set_per_process_memory_fraction(settings["gpu_memory_fraction"], device)
        if torch.cuda.mem_get_info()[0] < 2 * 1024**3:
            raise RuntimeError("Less than 2 GiB free GPU memory; respect existing processes")
    amp = bool(settings["amp"] and device.type == "cuda")
    run_id = uuid.uuid4().hex[:8]
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=False)
    write_json(directory / "config.json", config)
    provenance = {"created_at":utc_now(), "git":git_state(), "environment":environment(),
                  "scope":config["scope"], "run_id":run_id,
                  "research":config["research"], "source_sha256":config["research"]["source_sha256"],
                  "pretrained":weight_record(config["model"]["id"], config["model"]["weights_manifest"]),
                  "device":str(device), "gpu":torch.cuda.get_device_name(device) if device.type=="cuda" else None}
    write_json(directory / "provenance.json", provenance)
    with start_run(config, directory, "smoke" if smoke else "train", directory.name, run_id) as run:
        write_json(directory / "wandb-run.json", {"id":run.id, "url":run.url})
        frame, root, audit = load_development(config["data"]["prepared_dir"])
        provenance.update(data_audit_sha256=file_hash(Path(config["data"]["prepared_dir"])/"audit-summary.json"),
                          manifest_sha256=audit["files"]["development.csv"])
        write_json(directory / "provenance.json", provenance)
        train = frame.loc[frame.cv_fold != fold].copy()
        val = frame.loc[frame.cv_fold == fold].copy()
        if set(train.group_id) & set(val.group_id):
            raise ValueError("Train/validation group leakage")
        pointer = Path(config["data"]["prepared_dir"]) / "wandb-run.json"
        if pointer.exists() and config["tracking"]["mode"] == "online":
            artifact_ref = json.loads(pointer.read_text()).get("artifact")
            if artifact_ref:
                run.use_artifact(artifact_ref, type="data-provenance")
        torch.hub.set_dir("artifacts/torch-cache")
        standardization = {"mean": float(train.age_years.mean()), "std": float(train.age_years.std(ddof=1))} if family == "diagnostic" else None
        provenance["target_standardization"] = standardization
        provenance["loss_definition"] = "mean(raw_age_huber_delta5) / training_age_std**2" if standardization else "mean(raw_age_huber_delta5)"
        write_json(directory / "provenance.json", provenance)
        model = build_backbone(config["model"]["id"], config["model"]["weights_manifest"], age_standardization=standardization).to(device)
        provenance["model_parameters"] = sum(parameter.numel() for parameter in model.parameters())
        write_json(directory / "provenance.json", provenance)
        run.summary["model_parameters"] = provenance["model_parameters"]
        optimizer = grouped_optimizer(model, settings)
        write_json(directory / "optimizer-specification.json", optimizer_specification(model, optimizer))
        if config["tracking"]["mode"] == "online":
            run.use_artifact(config["research"]["control"]["artifact"], type="model")
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=settings["epochs"], eta_min=settings["min_lr"])
        scaler = torch.cuda.amp.GradScaler(enabled=amp, init_scale=settings.get("amp_init_scale",65536.0))
        criterion = StandardizedHuber(standardization["std"], settings["huber_delta"]) if standardization else nn.HuberLoss(delta=settings["huber_delta"])
        cache = None
        if config.get("execution", {}).get("pixel_cache"):
            from .pixel_cache import PixelCache
            cache = PixelCache(config["execution"]["pixel_cache"], frame, config["image"])
            if cache.audit["source_manifest_sha256"] != provenance["manifest_sha256"]:
                raise ValueError("Pixel cache was built from a different development manifest")
            provenance["pixel_cache"] = config["execution"]["pixel_cache"]
            write_json(directory / "provenance.json", provenance)
            cache_artifact = config["execution"]["pixel_cache"].get("artifact")
            if cache_artifact and config["tracking"]["mode"] == "online":
                run.use_artifact(cache_artifact, type="data-provenance")
        train_ds = DentalDataset(train, root, transforms(config["image"], True), cache=cache)
        val_ds = DentalDataset(val, root, transforms(config["image"], False), cache=cache)
        val_loader = DataLoader(val_ds, batch_size=settings["batch_size"], shuffle=False,
                                num_workers=settings["num_workers"], pin_memory=device.type=="cuda",
                                worker_init_fn=seed_worker, generator=torch.Generator().manual_seed(seed))
        dummy = regression_metrics(val.age_years.to_numpy(), np.full(len(val), train.age_years.median()))
        write_json(directory / "dummy-validation.json", dummy)
        run.summary.update({"dummy_val_mae":dummy["mae"], "train_n":len(train), "validation_n":len(val),
                            "holdout_evaluated":False, "manifest_sha256":provenance["manifest_sha256"],
                            "git_commit":provenance["git"]["commit"], "scope":config["scope"]})
        best_score, best_epoch, bad_epochs, history = float("inf"), None, 0, []
        max_batches = 2 if smoke else None
        for epoch in range(1, settings["epochs"]+1):
            start = time.monotonic()
            model.train()
            generator = torch.Generator().manual_seed(seed + epoch)
            sampler = None
            if settings["lds_sampling"]:
                sampler = WeightedRandomSampler(torch.as_tensor(lds_weights(train.age_years), dtype=torch.double),
                                                num_samples=len(train), replacement=True, generator=generator)
            loader = DataLoader(train_ds, batch_size=settings["batch_size"], shuffle=sampler is None,
                                sampler=sampler, num_workers=settings["num_workers"], pin_memory=device.type=="cuda",
                                worker_init_fn=seed_worker, generator=generator)
            total_loss, seen, optimizer_steps, skipped_steps = 0.0, 0, 0, 0
            for batch_index, batch in enumerate(loader):
                if max_batches is not None and batch_index >= max_batches:
                    break
                optimizer.zero_grad(set_to_none=True)
                x, y = batch["image"].to(device), batch["age"].to(device)
                with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=amp):
                    prediction = model(x).reshape(-1)
                    loss = criterion(prediction, y)
                if not torch.isfinite(loss):
                    raise RuntimeError("Non-finite training loss")
                scaler.scale(loss).backward()
                scaler.unscale_(optimizer)
                nn.utils.clip_grad_norm_(model.parameters(), settings["clip_grad_norm"])
                previous_scale = scaler.get_scale()
                scaler.step(optimizer)
                scaler.update()
                if scaler.get_scale() < previous_scale:
                    skipped_steps += 1
                else:
                    optimizer_steps += 1
                total_loss += float(loss.detach()) * len(y)
                seen += len(y)
            if optimizer_steps == 0:
                raise RuntimeError("No optimizer update completed; inspect AMP overflows before accepting this run")
            scheduler.step()
            predictions = predict(model, val_loader, device, amp, max_batches)
            validation = val.merge(predictions, on="sample_id", how="inner", validate="one_to_one")
            if not smoke and len(validation) != len(val):
                raise ValueError("Incomplete validation predictions")
            metrics = regression_metrics(validation.age_years, validation.prediction)
            selection = settings["selection"]
            if selection not in {"mae", "composite"}:
                raise ValueError(f"Unknown selection criterion: {selection}")
            score = metrics["mae"] if selection == "mae" else 0.5*(metrics["mae"]+metrics["macro_mae"])
            improved = score < best_score - 1e-4
            if improved:
                best_score = score
                best_epoch = epoch
            bad_epochs = 0 if improved else bad_epochs+1
            row = {"epoch":epoch, "train_loss":total_loss/seen, "val_mae":metrics["mae"],
                   "optimizer_steps":optimizer_steps, "amp_skipped_steps":skipped_steps,
                   "val_rmse":metrics["rmse"], "val_macro_mae":metrics["macro_mae"], "val_selection":score,
                   "learning_rate":optimizer.param_groups[0]["lr"], "seconds":time.monotonic()-start,
                   "head_learning_rate":optimizer.param_groups[1]["lr"],
                   "val_prediction_std":float(validation.prediction.to_numpy(dtype=np.float64).std()),
                   "val_prediction_unique":int(validation.prediction.nunique())}
            history.append(row)
            pd.DataFrame(history).to_csv(directory / "history.csv", index=False)
            state = {"model":model.state_dict(), "optimizer":optimizer.state_dict(),
                     "scheduler":scheduler.state_dict(), "scaler":scaler.state_dict(),
                     "epoch":epoch, "best_score":best_score, "bad_epochs":bad_epochs,
                     "config":config, "provenance":provenance,
                     "rng_python":random.getstate(), "rng_numpy":np.random.get_state(),
                     "rng_torch":torch.get_rng_state(),
                     "rng_cuda":torch.cuda.get_rng_state_all() if device.type=="cuda" else None}
            atomic_save(directory/"last.pt", state)
            if improved:
                atomic_save(directory/"best.pt", state)
                validation[["sample_id","source","age_years","age_bin","cv_fold","prediction"]].to_csv(directory/"validation_predictions.csv",index=False)
                write_json(directory/"best-metrics.json",metrics)
                if config["tracking"].get("upload_checkpoints", True):
                    log_files(run, f"server-checkpoint-{run_id}", "checkpoint", [directory/"best.pt"],
                              metadata={"epoch":epoch, "validation_score":score, "scope":config["scope"]})
            run.log(row, step=epoch)
            print(json.dumps(row), flush=True)
            if bad_epochs >= settings["patience"]:
                break
        best_metrics = json.loads((directory/"best-metrics.json").read_text())
        best_predictions = pd.read_csv(directory/"validation_predictions.csv")
        write_json(directory/"subgroup-metrics.json", subgroup_metrics(best_predictions))
        run.summary.update({f"best_val/{k}":v for k,v in best_metrics.items() if v is not None})
        run.summary.update({"best_epoch":best_epoch, "completed_epochs":len(history)})
        artifact_paths = [directory/p for p in ["config.json","provenance.json","history.csv","best-metrics.json","subgroup-metrics.json","dummy-validation.json","optimizer-specification.json"]]
        if config["tracking"].get("upload_predictions",True):
            artifact_paths.append(directory/"validation_predictions.csv")
        if config["tracking"].get("upload_checkpoints",True):
            artifact_paths.extend([directory/"best.pt",directory/"last.pt"])
        checksums = {p.name:file_hash(p) for p in artifact_paths}
        write_json(directory/"checksums.json", checksums)
        artifact_paths.append(directory/"checksums.json")
        artifact = log_files(run, f"server-{config['name']}-f{fold}-{run_id}", "smoke" if smoke else "model", artifact_paths,
                             metadata={"scope":config["scope"], "manifest_sha256":provenance["manifest_sha256"]})
        if config["tracking"]["mode"] == "online":
            artifact.wait()
            artifact_ref = artifact.qualified_name
        else:
            artifact_ref = None
        result_record = {"status":"complete", "scope":config["scope"], "run_id":run_id,
                    "best_metrics":best_metrics, "epochs":len(history), "best_epoch":best_epoch, "artifact":artifact_ref,
                    "wandb_url":run.url, "holdout_evaluated":False}
    write_json(directory/"result.json", result_record)
    print(f"Completed: {directory}", flush=True)
    return directory
