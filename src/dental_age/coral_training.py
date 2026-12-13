"""Style-controlled CORAL UDA; only source labels select immutable checkpoints."""
import hashlib
import json
from pathlib import Path
import random
import time

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

from .backbones import StandardizedHuber, weight_record
from .convnext_lr import grouped_optimizer, optimizer_specification
from .cross_site import METADATA, advance_selection, evaluation_report, partitions, source_standardization, split_audit
from .cross_validation import named_metrics
from .data import load_development
from .provenance import environment, file_hash, git_state, utc_now, write_json
from .representation import build_representation
from .style_augmentation import StyleDataset
from .coral import SCOPE, UDA, TargetStream, adaptation_partition, adaptation_audit, coral_objective, require_stateless_backbone
from .tracking import log_files, start_run
from .training import atomic_save, predict, seed_everything, seed_worker

PAYLOADS = ["config.json", "provenance.json", "split-audit.json", "history.csv", "source-epoch-predictions.csv",
    "source-validation-predictions.csv", "target-predictions.csv", "metrics.json", "subgroups.csv", "paired-bootstrap.csv",
    "optimizer-specification.json", "selection.json", "checkpoint-replay.json", "best.pt", "last.pt", "adaptation-audit.json", "adaptation-manifest.csv", "coral-steps.csv"]


def state_digest(state):
    digest = hashlib.sha256()
    for name, tensor in state.items():
        value = tensor.detach().cpu().contiguous()
        digest.update(name.encode()+str(value.dtype).encode()+str(tuple(value.shape)).encode()+value.numpy().tobytes())
    return digest.hexdigest()


def initialize(config, train, device):
    """Only original pinned external pretrained weights; never load a mixed-site model."""
    standardization = source_standardization(train)
    torch.hub.set_dir("artifacts/torch-cache")
    model = build_representation(config, standardization)
    if torch.count_nonzero(model.head[-1].weight) or torch.count_nonzero(model.head[-1].bias):
        raise ValueError("Source-only regression head must start at zero")
    fingerprint = state_digest(model.backbone.state_dict())
    return model.to(device), standardization, fingerprint


def loader(config, frame, root, train=False, epoch=None):
    dataset = StyleDataset(frame, root, "dualview_320", train, config["image"]["style"], config["seed"], epoch)
    return DataLoader(dataset, batch_size=16, shuffle=train, num_workers=2, pin_memory=True,
        worker_init_fn=seed_worker, generator=torch.Generator().manual_seed(config["seed"]+(epoch if train else 0)))


def evaluate(model, frame, batches, device):
    values = predict(model, batches, device, True)
    result = frame[METADATA].merge(values, on="sample_id", how="left", validate="one_to_one")
    if len(result) != len(frame) or not np.isfinite(result.prediction).all(): raise ValueError("Incomplete/nonfinite inference")
    return result, named_metrics(result.age_years, result.prediction)


def train_source(config, train, source_val, root, directory, run, device, provenance, adaptation):
    """Only the explicit label-free target whitelist can influence feature alignment."""
    source = config["cross_site"]["source"]
    if not train.source.eq(source).all() or not source_val.source.eq(source).all(): raise ValueError("Source-only training violated")
    if train.cv_fold.eq(0).any() or not source_val.cv_fold.eq(0).all() or set(train.group_id)&set(source_val.group_id):
        raise ValueError("Source partition leakage")
    if config["uda"] != UDA: raise ValueError("Unregistered adaptation recipe")
    settings = config["training"]
    model, standardization, fingerprint = initialize(config, train, device)
    require_stateless_backbone(model)
    provenance.update(uda=UDA, target_labels_used_for_training=False, target_evaluation_used_for_training=False,
        target_adaptation_images_used_for_training=True, backbone_buffer_count=0,
        target_standardization=standardization, source_training_median=float(train.age_years.median()),
        initialization_backbone_sha256=fingerprint, initialization="original_external_pretrained_weights",
        model_parameters=sum(p.numel() for p in model.parameters()), source_train_n=len(train), source_validation_n=len(source_val),
        loss_definition="mean(raw_age_huber_delta5) / source_training_age_std**2",
        objective_definition="standardized_source_huber + 0.10 * mean(global_coral, local_coral)")
    write_json(directory/"provenance.json", provenance)
    optimizer = grouped_optimizer(model, settings)
    write_json(directory/"optimizer-specification.json", optimizer_specification(model, optimizer))
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=20, eta_min=1e-6)
    scaler = torch.cuda.amp.GradScaler(enabled=True, init_scale=65536.)
    criterion = StandardizedHuber(standardization["std"], 5.)
    validation_loader = loader(config, source_val, root)
    best_score, best_epoch, bad = float("inf"), None, 0
    history, epoch_predictions, steps = [], [], []
    for epoch in range(1, 21):
        started = time.monotonic()
        model.train()
        total, seen, updates, skips = 0., 0, 0, 0
        components = np.zeros(4)
        stream = TargetStream(config,adaptation,root,epoch,device)
        for step,batch in enumerate(loader(config, train, root, train=True, epoch=epoch),1):
            optimizer.zero_grad(set_to_none=True)
            images, ages = batch["image"].to(device), batch["age"].to(device)
            target_batch = stream.next()
            target_images = target_batch["image"].to(device)
            with torch.autocast(device_type="cuda", dtype=torch.float16):
                loss, values = coral_objective(model,images,ages,target_images,stream,criterion,UDA["weight"])
            numeric = [float(value.detach()) for value in values]
            components += np.asarray(numeric)*len(ages)
            if not torch.isfinite(loss): raise RuntimeError("Nonfinite source-training loss")
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.)
            scale = scaler.get_scale()
            scaler.step(optimizer)
            scaler.update()
            if scaler.get_scale() < scale: skips += 1
            else: updates += 1
            total += float(loss.detach())*len(ages)
            seen += len(ages)
            steps.append({"epoch":epoch,"step":step,"source_n":len(ages),"target_n":len(target_images),
                "age_loss":numeric[0],"coral_global":numeric[1],"coral_local":numeric[2],"coral_loss":numeric[3],
                "weighted_coral_loss":UDA["weight"]*numeric[3],"total_loss":float(loss.detach()),
                "amp_scale_before":scale,"amp_scale_after":scaler.get_scale(),
                "optimizer_updated":scaler.get_scale()>=scale,"target_cycle":stream.cycles,
                "source_ids":json.dumps(batch["sample_id"]),"target_ids":json.dumps(target_batch["sample_id"])})
            del loss,values,target_images,images,ages
        if not updates: raise RuntimeError("No real source optimizer updates")
        scheduler.step()
        prediction, metrics = evaluate(model, source_val, validation_loader, device)
        prediction["epoch"] = epoch
        epoch_predictions.append(prediction)
        best_score, best_epoch, bad, improved = advance_selection(best_score, best_epoch, bad, epoch, metrics["mae"])
        row = {"epoch": epoch, "train_loss": total/seen, **metrics, "selection_score": metrics["mae"],
            "optimizer_updates": updates, "amp_skips": skips, "backbone_lr": optimizer.param_groups[0]["lr"],
            "head_lr": optimizer.param_groups[1]["lr"], "seconds": time.monotonic()-started,
            "train_age_loss":components[0]/seen,"train_coral_global":components[1]/seen,
            "train_coral_local":components[2]/seen,"train_coral_loss":components[3]/seen,
            "weighted_coral_loss":UDA["weight"]*components[3]/seen,
            "target_exposures":stream.exposures,"target_unique":len(stream.ids),"target_cycles":stream.cycles}
        history.append(row)
        pd.DataFrame(steps).to_csv(directory/"coral-steps.csv",index=False)
        pd.DataFrame(history).to_csv(directory/"history.csv", index=False)
        pd.concat(epoch_predictions).to_csv(directory/"source-epoch-predictions.csv", index=False)
        state = {"model": model.state_dict(), "optimizer": optimizer.state_dict(), "scheduler": scheduler.state_dict(),
            "scaler": scaler.state_dict(), "epoch": epoch, "best_score": best_score, "bad_epochs": bad,
            "config": config, "provenance": provenance, "rng_python": random.getstate(), "rng_numpy": np.random.get_state(),
            "rng_torch": torch.get_rng_state(), "rng_cuda": torch.cuda.get_rng_state_all(), "uda_state": stream.state_dict()}
        atomic_save(directory/"last.pt", state)
        if improved:
            atomic_save(directory/"best.pt", state)
            prediction.drop(columns="epoch").to_csv(directory/"source-validation-predictions.csv", index=False)
            log_files(run, f"cross-site-checkpoint-{run.id}", "checkpoint", [directory/"best.pt"],
                metadata={"epoch": epoch, "source_validation_mae": metrics["mae"], "scope": SCOPE, "target_scored": False})
        run.log({"source_validation/"+k: v for k, v in row.items()}, step=epoch)
        print(json.dumps({"source_validation": row, "target_scored": False}), flush=True)
        if bad >= 5: break
    selection = {"best_epoch": best_epoch, "completed_epochs": len(history), "source_validation_mae": best_score,
        "bad_epochs": bad, "criterion": "source_validation_mae", "target_scored_during_selection": False,
        "selected_at": utc_now(), "best_sha256": file_hash(directory/"best.pt")}
    write_json(directory/"selection.json", selection)
    model.load_state_dict(torch.load(directory/"best.pt", map_location="cpu")["model"], strict=True)
    replay, _ = evaluate(model, source_val, validation_loader, device)
    expected = pd.read_csv(directory/"source-validation-predictions.csv")
    if not np.allclose(replay.prediction, expected.prediction, rtol=0, atol=1e-6): raise ValueError("Source best checkpoint replay differs")
    return model, replay, selection


def train_direction(config, directory):
    if git_state()["dirty"]: raise ValueError("Start source-only training from clean committed sources")
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(4)
    seed_everything(20260903, True)
    device = torch.device("cuda", torch.cuda.current_device())
    torch.cuda.set_per_process_memory_fraction(.2, device)
    if torch.cuda.mem_get_info()[0] < 12*1024**3: raise RuntimeError("Wait for at least 12 GiB GPU memory")
    provenance = {"created_at": utc_now(), "git": git_state(), "environment": environment(), "scope": SCOPE,
        "source_sha256": config["research"]["source_sha256"], "seed": 20260903, "validation_fold": 0,
        "pretrained": weight_record(config["model"]["id"], config["model"]["weights_manifest"])}
    write_json(directory/"config.json", config)
    with start_run(config, directory, "cross-site-coral-uda", config["name"]) as run:
        write_json(directory/"wandb-run.json", {"id": run.id, "url": run.url})
        frame, root, data_audit = load_development(config["data"]["prepared_dir"])
        train, val, target = partitions(frame, config["cross_site"]["direction"])
        provenance.update(manifest_sha256=data_audit["files"]["development.csv"],
            data_audit_sha256=file_hash(Path(config["data"]["prepared_dir"])/"audit-summary.json"))
        write_json(directory/"split-audit.json", split_audit(frame)[config["cross_site"]["direction"]])
        adaptation=adaptation_partition(frame)
        write_json(directory/"adaptation-audit.json",adaptation_audit(frame,adaptation))
        adaptation.to_csv(directory/"adaptation-manifest.csv",index=False)
        model, source_predictions, selected = train_source(config, train, val, root, directory, run, device, provenance, adaptation)
        # The target loader and target scores are created ONLY after immutable selection.json exists.
        target_started = utc_now()
        target_loader = loader(config, target, root)
        target_predictions, _ = evaluate(model, target, target_loader, device)
        target_predictions.to_csv(directory/"target-predictions.csv", index=False)
        model.load_state_dict(torch.load(directory/"best.pt", map_location="cpu")["model"], strict=True)
        replay, _ = evaluate(model, target, target_loader, device)
        if not np.array_equal(replay.prediction, target_predictions.prediction): raise ValueError("Serialized target inference replay differs")
        if file_hash(directory/"best.pt") != selected["best_sha256"]: raise ValueError("Best model changed during target evaluation")
        metrics, subgroups, comparisons = evaluation_report(train, val, target, source_predictions.prediction, target_predictions.prediction)
        write_json(directory/"metrics.json", metrics)
        pd.DataFrame(subgroups).to_csv(directory/"subgroups.csv", index=False)
        pd.DataFrame(comparisons).to_csv(directory/"paired-bootstrap.csv", index=False)
        write_json(directory/"checkpoint-replay.json", {"all_passed": True, "source_replay_atol": 1e-6,
            "serialized_target_prediction_bitwise_equal": True, "selected_at": selected["selected_at"],
            "target_inference_started_at": target_started, "target_scored_only_after_selection": True,
            "best_sha256_before_and_after_target_inference": selected["best_sha256"]})
        for role in ["source_validation", "target"]:
            for method in ["model", "source_median"]:
                run.summary.update({f"{role}/{method}/{k}": v for k, v in metrics[role][method].items() if v is not None})
        run.summary.update({"holdout_evaluated": False, "target_used_for_selection": False, "best_epoch": selected["best_epoch"],
            "completed_epochs": selected["completed_epochs"], "source_train_n": len(train), "source_validation_n": len(val), "target_n": len(target),
            "target_adaptation_n":len(adaptation),"target_adaptation_images_used_for_training":True,
            "target_labels_used_for_training":False,"target_evaluation_used_for_training":False})
        write_json(directory/"checksums.json", {name: file_hash(directory/name) for name in PAYLOADS})
        artifact = log_files(run, f"server-cross-site-{config['cross_site']['direction']}-{run.id}", "model",
            [directory/name for name in PAYLOADS+["checksums.json"]], metadata={"scope": SCOPE})
        artifact.wait()
        result = {"status": "complete", "scope": SCOPE, "direction": config["cross_site"]["direction"], "run_id": run.id,
            "wandb_url": run.url, "artifact": artifact.qualified_name, "selection": selected, "metrics": metrics,
            "holdout_evaluated": False, "target_used_for_selection": False,
            "target_adaptation_images_used_for_training":True,"target_labels_used_for_training":False,
            "target_evaluation_used_for_training":False}
    write_json(directory/"result.json", result)
    return result
