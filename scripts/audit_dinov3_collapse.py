"""Bounded technical audit of saved DINOv3 runs; no validation/model ranking."""
import argparse
import gc
import hashlib
import json
import math
from pathlib import Path
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import numpy as np
import pandas as pd
import torch
from torch import nn

from dental_age.backbones import REGISTRY, build_backbone, StandardizedHuber, weight_record
from dental_age.backbone_study import atomic_json, verify_study
from dental_age.data import load_config, load_development
from dental_age.pixel_cache import PixelCache
from dental_age.provenance import environment, file_hash, git_state, utc_now, write_json
from dental_age.tracking import start_run, log_files
from dental_age.training import DentalDataset, transforms, seed_everything


def finite_float(value):
    value = float(value)
    return value if math.isfinite(value) else None


def vector_summary(values):
    values = np.asarray(values, dtype=np.float64)
    return {"shape": list(values.shape), "finite": bool(np.isfinite(values).all()),
            "std": finite_float(values.std()), "min": finite_float(values.min()),
            "max": finite_float(values.max()), "unique": int(np.unique(values).size)}


def representation_summary(features):
    features = np.asarray(features, dtype=np.float64)
    if features.ndim != 2 or len(features) < 2:
        raise ValueError("Representation summary requires at least two rows")
    variation = features.std(axis=0)
    return {"shape": list(features.shape), "finite": bool(np.isfinite(features).all()),
            "mean_coordinate_std": finite_float(variation.mean()),
            "max_coordinate_std": finite_float(variation.max()),
            "varying_coordinates_above_1e_minus6": int((variation > 1e-6).sum()),
            "rms": finite_float(np.sqrt(np.mean(features ** 2)))}


def compare_states(initial, saved, parameter_names):
    rows = []
    for name in parameter_names:
        first, last = initial[name].double(), saved[name].double()
        if first.shape != last.shape:
            raise ValueError(f"Checkpoint shape changed: {name}")
        norm = float(torch.linalg.norm(first))
        delta = float(torch.linalg.norm(last - first))
        rows.append({"parameter": name, "elements": first.numel(),
                     "initial_l2": norm, "change_l2": delta,
                     "relative_l2_change": delta / norm if norm > 0 else None,
                     "max_abs_change": float((last - first).abs().max()),
                     "finite": bool(torch.isfinite(last).all())})
    return rows


def select_training_rows(frame, count):
    train = frame.loc[frame.cv_fold != 0]
    strata = list(train.groupby(["source", "age_bin"], sort=True, observed=True))
    indices, offset = [], 0
    while len(indices) < count:
        before = len(indices)
        for _, group in strata:
            if offset < len(group):
                indices.append(group.index[offset])
                if len(indices) == count:
                    break
        if len(indices) == before:
            raise ValueError("Insufficient training rows for the bounded audit")
        offset += 1
    chosen = frame.loc[indices].copy()
    if (chosen.cv_fold == 0).any():
        raise ValueError("Audit computation must exclude validation fold 0")
    return chosen


def layer_trace(model, images, batch_size, amp):
    collected = {}
    handles = []
    base = getattr(model, "backbone", model)
    prefix_tokens = getattr(base, "num_prefix_tokens", 0)
    names = {"stem", "stages.0", "stages.1", "stages.2", "stages.3", "norm_pre",
             "head.global_pool", "head.norm", "head.fc", "blocks.0", "blocks.5", "blocks.11",
             "norm", "fc_norm", "head", "features.0", "features.1", "features.3", "features.5", "features.7",
             "classifier.0", "classifier.1", "classifier.2"}
    names |= {"backbone." + name for name in list(names)}
    names |= {"backbone", "head.0", "head.2"}

    def capture(name):
        def hook(module, arguments, output):
            if not torch.is_tensor(output):
                return
            value = output.detach().float()
            pooled = value.mean(dim=(2, 3)) if value.ndim == 4 else value[:, prefix_tokens:].mean(dim=1) if value.ndim == 3 else value
            record = collected.setdefault(name, {"pooled": [], "absmax": 0., "finite": True})
            record["pooled"].append(pooled.cpu().numpy())
            maximum = finite_float(value.abs().max())
            record["absmax"] = max(record["absmax"], maximum) if record["absmax"] is not None and maximum is not None else None
            record["finite"] &= bool(torch.isfinite(value).all())
        return hook

    for name, module in model.named_modules():
        if name in names:
            handles.append(module.register_forward_hook(capture(name)))
    predictions = []
    model.eval()
    try:
        with torch.no_grad():
            for part in images.split(batch_size):
                with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=amp):
                    predictions.append(model(part).detach().float().cpu().numpy().reshape(-1))
    finally:
        for handle in handles:
            handle.remove()
    layers = {}
    for name, record in collected.items():
        features = np.concatenate(record.pop("pooled"))
        if features.ndim == 1:
            features = features[:, None]
        layers[name] = {**representation_summary(features), **record}
    return {"prediction": vector_summary(np.concatenate(predictions)), "layers": layers,
            "trace_reduction": "spatial channel mean; patch-token mean excluding prefix tokens for rank-3 ViT activations"}


def gradient_audit(model, images, targets, criterion):
    model.eval()
    model.zero_grad(set_to_none=True)
    loss = criterion(model(images).reshape(-1), targets)
    loss.backward()
    groups = {"backbone": {"norm_squared": 0., "nonzero_tensors": 0, "gradient_tensors": 0, "finite": True},
              "head": {"norm_squared": 0., "nonzero_tensors": 0, "gradient_tensors": 0, "finite": True}}
    external = hasattr(model, "backbone")
    classifier = model.get_classifier() if hasattr(model, "get_classifier") else model.classifier[2] if not external else model.head
    head_ids = {id(p) for p in classifier.parameters()}
    for name, parameter in model.named_parameters():
        group = groups["head" if id(parameter) in head_ids else "backbone"]
        if parameter.grad is not None:
            gradient = parameter.grad.detach().double()
            group["gradient_tensors"] += 1
            group["nonzero_tensors"] += int(bool(torch.count_nonzero(gradient)))
            group["finite"] &= bool(torch.isfinite(gradient).all())
            group["norm_squared"] += float(gradient.square().sum())
    for group in groups.values():
        group["l2_norm"] = finite_float(math.sqrt(group.pop("norm_squared")))
    model.zero_grad(set_to_none=True)
    return {"mode": "FP32 eval-mode autograd; no optimizer step", "loss": finite_float(loss), **groups}


def run_canary(specification, images, targets, settings):
    seed_everything(settings["seed"], True)
    model = build_backbone(specification["model_id"], settings["weights"]).cuda()
    classifier = model.get_classifier() if hasattr(model, "get_classifier") else model.classifier[2]
    head = list(classifier.parameters())
    head_ids = {id(p) for p in head}
    backbone = [p for p in model.parameters() if id(p) not in head_ids]
    if specification["backbone_lr"] == 0:
        for parameter in backbone:
            parameter.requires_grad_(False)
    optimizer = torch.optim.AdamW([{"params": backbone, "lr": specification["backbone_lr"]},
                                   {"params": head, "lr": specification["head_lr"]}], weight_decay=1e-4)
    scaler = torch.cuda.amp.GradScaler(enabled=specification["amp"], init_scale=65536.)
    criterion = nn.HuberLoss(delta=5.)
    batches = list(zip(images.split(settings["batch_size"]), targets.split(settings["batch_size"])))
    trajectory, updates, skipped = [], 0, 0

    def observation():
        trace = layer_trace(model, images, settings["batch_size"], False)
        last = "head.norm" if "head.norm" in trace["layers"] else "classifier.0"
        return {"updates": updates, "skipped": skipped, "prediction": trace["prediction"],
                "head_features": trace["layers"].get(last),
                "stage3": trace["layers"].get("stages.3")}

    trajectory.append(observation())
    try:
        for attempt in range(settings["max_attempts"]):
            model.train()
            optimizer.zero_grad(set_to_none=True)
            # An AMP skip must retry the same batch: all arms must see the
            # same successful-update input sequence despite different skips.
            x, y = batches[updates % len(batches)]
            with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=specification["amp"]):
                loss = criterion(model(x).reshape(-1), y)
            if not torch.isfinite(loss):
                raise ValueError("Non-finite canary training loss")
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            norm = nn.utils.clip_grad_norm_(model.parameters(), 5.)
            scale = scaler.get_scale()
            scaler.step(optimizer)
            scaler.update()
            if scaler.get_scale() < scale:
                skipped += 1
            else:
                updates += 1
                if updates in {1, 2, 4, 8, 16, settings["max_updates"]}:
                    trajectory.append({**observation(), "last_training_loss": float(loss),
                                       "gradient_norm_preclip": finite_float(norm), "amp_scale": scaler.get_scale()})
            if updates == settings["max_updates"]:
                break
        if updates < settings["max_updates"]:
            raise ValueError("Bounded canary exhausted its attempts before requested optimizer updates")
        result = {"status": "complete", "specification": specification, "trajectory": trajectory,
                  "attempts": attempt + 1, "batch_schedule": "successful-update-index; retry same batch on AMP skip"}
    except (ValueError, RuntimeError) as error:
        result = {"status": "observed-technical-failure", "error": str(error), "specification": specification, "trajectory": trajectory}
    del model, optimizer, scaler
    gc.collect()
    torch.cuda.empty_cache()
    return result


def run_audit(config_path):
    config = load_config(config_path)
    if git_state()["dirty"]:
        raise RuntimeError("Commit audit source/config before the tracked diagnostic")
    study, policy = verify_study(config["study"])
    if (config["seed"] != study["seed"] or config["max_updates"] > 32 or config["max_attempts"] > 64 or
            config["input_images"] > 32 or config["batch_size"] > 8 or config["gpu_memory_fraction"] > .20 or
            config["scope"] != "technical-diagnostic-no-model-ranking"):
        raise ValueError("Audit must keep the frozen seed and bounded technical-only resource budget")
    baseline = load_config(policy["base_config"])
    directory = Path(config["output"])
    directory.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(config["cpu_threads"])
    torch.cuda.set_per_process_memory_fraction(config["gpu_memory_fraction"])
    seed_everything(config["seed"], True)
    state = json.loads((Path(study["output"]) / "status.json").read_text())
    provenance = {"created_at": utc_now(), "git": git_state(), "environment": environment(),
                  "scope": config["scope"], "source_sha256": file_hash(__file__),
                  "config_sha256": file_hash(config_path), "study_sha256": file_hash(config["study"]),
                  "manifest_sha256": policy["data"]["manifest_sha256"], "weights_sha256": study["weights_sha256"],
                  "seed": config["seed"], "holdout_evaluated": False, "scientific_training_runs": 0}
    write_json(directory / "config.json", config)
    write_json(directory / "provenance.json", provenance)
    tracking = {**baseline["tracking"], "group": config["name"]}
    outputs = {"frozen_features": {}, "training_runs": [], "checkpoints": [], "forward": [], "gradients": [], "canaries": []}
    input_artifacts = set()
    reuse = config.get("reuse_saved_audit")
    previous_input_hash = None
    if reuse:
        previous_root = Path(reuse["directory"])
        previous_result = json.loads((previous_root / "result.json").read_text())
        previous_provenance = json.loads((previous_root / "provenance.json").read_text())
        if (previous_result["status"] != "complete" or not previous_result["all_sha256_match"] or
                previous_result["artifact"] != reuse["artifact"] or
                file_hash(previous_root / "checksums.json") != reuse["checksums_sha256"] or
                previous_provenance["study_sha256"] != provenance["study_sha256"] or
                previous_provenance["manifest_sha256"] != provenance["manifest_sha256"]):
            raise ValueError("Prior saved-checkpoint audit provenance changed")
        for name, digest in json.loads((previous_root / "checksums.json").read_text()).items():
            if file_hash(previous_root / name) != digest:
                raise ValueError("Prior audit payload changed")
        for name in outputs:
            if name != "canaries":
                outputs[name] = json.loads((previous_root / f"{name}.json").read_text())
        previous_input_hash = json.loads((previous_root / "input-summary.json").read_text())["ordered_sample_ids_sha256"]
        provenance["saved_checkpoint_evidence_reused_from"] = {**reuse, "original_source_sha256": previous_provenance["source_sha256"]}
        write_json(directory / "provenance.json", provenance)
        input_artifacts.add((previous_result["artifact"], "diagnostic-audit"))
    with start_run({**config, "tracking": tracking}, directory, "technical-audit", config["name"]) as run:
        write_json(directory / "wandb-run.json", {"id": run.id, "url": run.url})
        frame, image_root, _ = load_development(baseline["data"]["prepared_dir"], verify_images=False)
        for model_id in ([] if reuse else config["models"]):
            probe = state["jobs"]["probe-" + model_id]
            folder = Path(probe["directory"])
            features = np.load(folder / "features.npy", mmap_mode="r")
            reference = json.loads((folder / "feature-provenance.json").read_text())
            if file_hash(folder / "features.npy") != reference["sha256"]:
                raise ValueError("Frozen feature cache changed")
            outputs["frozen_features"][model_id] = {**representation_summary(features), "sha256": reference["sha256"], "artifact": probe["result"]["artifact"], "pretrained": weight_record(model_id, study["weights"])}
            input_artifacts.add((probe["result"]["artifact"], "backbone-probe"))
            for key, job in state["jobs"].items():
                if job["model_id"] != model_id or job["kind"] not in {"native", "diagnostic"}:
                    continue
                folder = Path(job["directory"])
                history = pd.read_csv(folder / "history.csv")
                prediction = pd.read_csv(folder / "validation_predictions.csv")
                result = json.loads((folder / "result.json").read_text())
                outputs["training_runs"].append({"job": key, "family": job["kind"], "fold": job["fold"],
                    "run_id": result["run_id"], "artifact": result["artifact"], "best_epoch": result["best_epoch"],
                    "completed_epochs": len(history), "optimizer_updates": int(history.optimizer_steps.sum()),
                    "amp_skips": int(history.amp_skipped_steps.sum()),
                    "first_epoch_loss": float(history.train_loss.iloc[0]), "last_epoch_loss": float(history.train_loss.iloc[-1]),
                    "saved_validation_prediction": vector_summary(prediction.prediction),
                    "wandb_url": result["wandb_url"]})
        chosen = select_training_rows(frame, config["input_images"])
        input_hash = hashlib.sha256("\n".join(chosen.sample_id).encode()).hexdigest()
        if previous_input_hash and previous_input_hash != input_hash:
            raise ValueError("Corrected canaries must use the exact prior audit training rows")
        cache = PixelCache(study["pixel_cache"], frame, baseline["image"])
        dataset = DentalDataset(chosen, image_root, transforms(baseline["image"], False), cache=cache)
        images = torch.stack([dataset[i]["image"] for i in range(len(dataset))]).cuda()
        targets = torch.stack([dataset[i]["age"] for i in range(len(dataset))]).cuda()
        write_json(directory / "input-summary.json", {"role": "training rows only; cv_fold != 0", "n": len(chosen),
            "selection": "deterministic round-robin over source/age-bin training strata", "source_counts": chosen.source.value_counts().to_dict(),
            "ordered_sample_ids_sha256": input_hash,
            "images_uploaded": False, "validation_or_holdout_used_in_canaries": False})
        for model_id in ([] if reuse else config["models"]):
            for family in config["families"]:
                key = f"{family}-{model_id}-f0"
                job = state["jobs"][key]
                folder = Path(job["directory"])
                old_provenance = json.loads((folder / "provenance.json").read_text())
                checksums = json.loads((folder / "checksums.json").read_text())
                standardization = old_provenance["target_standardization"]
                seed_everything(config["seed"], True)
                initial_model = build_backbone(model_id, study["weights"], age_standardization=standardization)
                initial = {name: value.detach().clone() for name, value in initial_model.state_dict().items()}
                parameter_names = [name for name, _ in initial_model.named_parameters()]
                del initial_model
                for checkpoint in config["checkpoints"]:
                    seed_everything(config["seed"], True)
                    model = build_backbone(model_id, study["weights"], age_standardization=standardization)
                    if checkpoint != "initial":
                        path = folder / f"{checkpoint}.pt"
                        if file_hash(path) != checksums[path.name]:
                            raise ValueError("Saved checkpoint checksum changed")
                        saved = torch.load(path, map_location="cpu")
                        model.load_state_dict(saved["model"], strict=True)
                        differences = compare_states(initial, saved["model"], parameter_names)
                        steps = sorted({float(v["step"]) for v in saved["optimizer"]["state"].values()})
                        outputs["checkpoints"].append({"job": key, "checkpoint": checkpoint, "sha256": checksums[path.name],
                            "epoch": saved["epoch"], "parameters": differences, "optimizer_state_steps": steps,
                            "optimizer_groups": [{"lr": g["lr"], "weight_decay": g["weight_decay"], "parameters": len(g["params"])} for g in saved["optimizer"]["param_groups"]]})
                        del saved
                    model = model.cuda().eval()
                    criterion = StandardizedHuber(standardization["std"]) if standardization else nn.HuberLoss(delta=5.)
                    for amp in (False, True):
                        trace = layer_trace(model, images, config["batch_size"], amp)
                        outputs["forward"].append({"job": key, "checkpoint": checkpoint, "precision": "FP16 AMP" if amp else "FP32", **trace})
                    gradient = gradient_audit(model, images[:config["batch_size"]], targets[:config["batch_size"]], criterion)
                    outputs["gradients"].append({"job": key, "checkpoint": checkpoint, **gradient})
                    del model
                    gc.collect()
                    torch.cuda.empty_cache()
                    atomic_json(directory / "status.json", {"status": "running", "phase": "saved-checkpoint-audit", "job": key, "checkpoint": checkpoint, "updated_at": utc_now()})
                    print(f"Audited {key}/{checkpoint}", flush=True)
                input_artifacts.add((job["result"]["artifact"], "model"))
                del initial
        for specification in config["canaries"]:
            settings = {**config, "weights": study["weights"]}
            result = run_canary(specification, images, targets, settings)
            outputs["canaries"].append(result)
            atomic_json(directory / "canaries-progress.json", outputs["canaries"])
            print(f"Canary {specification['name']}: {result['status']}", flush=True)
        for name, value in outputs.items():
            write_json(directory / f"{name}.json", value)
        for artifact, kind in sorted(input_artifacts):
            run.use_artifact(artifact, type=kind)
        summary = {"scope": config["scope"], "models": config["models"], "training_seed": config["seed"],
                   "holdout_evaluated": False, "validation_used_for_new_optimizer_updates": False,
                   "new_scientific_training_runs": 0, "canary_weights_saved": False,
                   "canary_max_updates_each": config["max_updates"], "canaries": len(config["canaries"]),
                   "forward_cases": len(outputs["forward"]), "checkpoint_drift_cases": len(outputs["checkpoints"]),
                   "saved_checkpoint_evidence_reused": bool(reuse), "fresh_forward_cases": 0 if reuse else len(outputs["forward"]),
                   "canary_batch_schedule": "successful-update-index; retry same batch on AMP skip",
                   "gpu_peak_gib": torch.cuda.max_memory_allocated() / 1024**3, "wandb_url": run.url}
        write_json(directory / "summary.json", summary)
        names = [f"{name}.json" for name in outputs] + ["summary.json", "input-summary.json", "provenance.json", "config.json"]
        write_json(directory / "checksums.json", {name: file_hash(directory / name) for name in names})
        artifact = log_files(run, config["name"], "diagnostic-audit", [directory / n for n in [*names, "checksums.json"]], metadata={"scope": config["scope"]})
        artifact.wait()
        restored = Path(artifact.download(root=str(directory / "restored")))
        for name, digest in json.loads((directory / "checksums.json").read_text()).items():
            if file_hash(restored / name) != digest:
                raise ValueError("Audit cloud restore checksum failed")
        result = {"status": "complete", "run_id": run.id, "wandb_url": run.url, "artifact": artifact.qualified_name,
                  "scope": config["scope"], "verified_files": len(names), "all_sha256_match": True}
        run.summary.update(summary)
    atomic_json(directory / "result.json", result)
    atomic_json(directory / "status.json", {**result, "completed_at": utc_now()})
    print(json.dumps(result), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/dinov3-collapse-audit-v2.yaml")
    run_audit(parser.parse_args().config)
