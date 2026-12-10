"""Bounded lower-backbone-LR family; completed study inputs remain immutable."""
import copy
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from .backbone_study import checked_payload, resolved_config, verify_study
from .cross_validation import _same_metrics, named_metrics, validate_predictions
from .data import load_config
from .metrics import regression_metrics
from .provenance import environment, file_hash

MODELS = ["convnext_tiny_dinov3", "convnext_tiny_imagenet"]
SCOPE = "convnext-lower-backbone-lr-development"


def grouped_optimizer(model, settings):
    """All existing parameters, in their original order, including norm/bias decay."""
    backbone = list(model.backbone.parameters())
    head = list(model.head.parameters())
    ordered = backbone + head
    if [id(p) for p in ordered] != [id(p) for p in model.parameters()]:
        raise ValueError("Backbone/head partition changed parameter order or coverage")
    if len({id(p) for p in ordered}) != len(ordered) or not all(p.requires_grad for p in ordered):
        raise ValueError("Duplicate or frozen optimizer parameters")
    return torch.optim.AdamW([
        {"params": backbone, "lr": settings["backbone_learning_rate"], "name": "backbone"},
        {"params": head, "lr": settings["learning_rate"], "name": "head"},
    ], lr=settings["learning_rate"], weight_decay=settings["weight_decay"])


def optimizer_specification(model, optimizer):
    names = {id(p): name for name, p in model.named_parameters()}
    return [{"name": group["name"], "initial_lr": group["lr"],
             "weight_decay": group["weight_decay"], "betas": list(group["betas"]),
             "eps": group["eps"], "parameters": [names[id(p)] for p in group["params"]],
             "elements": sum(p.numel() for p in group["params"])}
            for group in optimizer.param_groups]


def verify_followup(path, require_preflight=True):
    spec = load_config(path)
    study, _ = verify_study(spec["study"])
    if file_hash(spec["study"]) != spec["study_sha256"]:
        raise ValueError("Original study specification changed")
    if (spec["seed"] != 20260903 or spec["models"] != MODELS or spec["folds"] != [0]
            or spec["backbone_lr"] != 3e-5 or spec["head_lr"] != 2e-4
            or spec["changed_factors"] != ["backbone_learning_rate"]
            or spec["holdout_evaluated"] or spec["concurrent_training_processes"] != 1):
        raise ValueError("Follow-up is restricted to two matched fold-0 single-seed LR runs")
    output = Path(spec["output"]).resolve()
    if not output.is_relative_to(Path.cwd().resolve() / "runs"):
        raise ValueError("Follow-up output must remain in project runs/")
    for name, digest in spec["source_sha256"].items():
        if file_hash(name) != digest:
            raise ValueError(f"Frozen follow-up source changed: {name}")
    for model in MODELS:
        control = spec["controls"][model]
        result, _ = checked_payload(control["directory"], "backbone-head-diagnostic")
        if (file_hash(Path(control["directory"]) / "checksums.json") != control["checksums_sha256"]
                or result["artifact"] != control["artifact"] or result["run_id"] != control["run_id"]):
            raise ValueError("Pinned diagnostic control changed")
    if require_preflight:
        proof = spec["preflight"]
        if not proof:
            raise ValueError("LR optimizer/runtime preflight has not been finalized")
        if file_hash(proof["path"]) != proof["sha256"]:
            raise ValueError("LR preflight report changed")
        report = json.loads(Path(proof["path"]).read_text())
        if (not report["all_passed"] or not report["remote_restore_sha256_match"]
                or report["source_sha256"] != spec["source_sha256"]
                or report["environment"]["packages"] != environment()["packages"]
                or report["study_sha256"] != spec["study_sha256"]):
            raise ValueError("Missing matching optimizer/runtime/restore preflight")
    return spec, study


def followup_config(path, model_id, require_preflight=True):
    spec, _ = verify_followup(path, require_preflight)
    if model_id not in MODELS:
        raise ValueError("Model outside frozen two-run follow-up")
    config = resolved_config(spec["study"], model_id, "diagnostic", 0)
    control_research = copy.deepcopy(config["research"])
    config.update(name=f"convnext-lr-{model_id}", reference="07A.1-controlled-LR-followup",
                  deviation="Standardized diagnostic bundle; only backbone LR lowered to 3e-5.")
    config["training"]["backbone_learning_rate"] = spec["backbone_lr"]
    config["training"]["learning_rate"] = spec["head_lr"]
    config["research"].update(family="convnext-lower-backbone-lr", study=spec["name"],
                              study_config=str(path), study_sha256=file_hash(path),
                              changed_factors=spec["changed_factors"],
                              control=spec["controls"][model_id], control_research=control_research,
                              source_sha256={**control_research["source_sha256"], **spec["source_sha256"]})
    config["tracking"]["group"] = spec["name"]
    return config


def validate_followup(directory, config, manifest):
    """Recompute full membership, metrics, scheduler, stopping, and bundle integrity."""
    directory = Path(directory)
    result, checksums = checked_payload(directory, SCOPE)
    required = {"best.pt", "last.pt", "config.json", "provenance.json", "history.csv",
                "validation_predictions.csv", "best-metrics.json", "subgroup-metrics.json",
                "dummy-validation.json", "optimizer-specification.json"}
    if not required.issubset(checksums):
        raise ValueError("Incomplete LR scientific bundle")
    if json.loads((directory / "config.json").read_text()) != {**config, "scope": SCOPE}:
        raise ValueError("LR run differs from frozen resolved configuration")
    provenance = json.loads((directory / "provenance.json").read_text())
    if provenance["git"]["dirty"] or provenance["source_sha256"] != config["research"]["source_sha256"]:
        raise ValueError("Dirty or changed LR sources")
    if provenance["manifest_sha256"] != file_hash(Path(config["data"]["prepared_dir"]) / "development.csv"):
        raise ValueError("Development manifest changed")
    predictions = validate_predictions(pd.read_csv(directory / "validation_predictions.csv"), 0, manifest)
    metrics = regression_metrics(predictions.age_years, predictions.prediction)
    if not _same_metrics(metrics, result["best_metrics"]) or not _same_metrics(metrics, json.loads((directory / "best-metrics.json").read_text())):
        raise ValueError("LR metrics do not match saved predictions")
    if not _same_metrics(regression_metrics(predictions.age_years, predictions.dummy_prediction), json.loads((directory / "dummy-validation.json").read_text())):
        raise ValueError("Incorrect training-only dummy")
    history = pd.read_csv(directory / "history.csv")
    settings = config["training"]
    if history.epoch.tolist() != list(range(1, result["epochs"] + 1)) or (history.optimizer_steps <= 0).any():
        raise ValueError("Incomplete epochs or zero real updates")
    best, selected, bad = float("inf"), None, 0
    for row in history.itertuples():
        if bad >= settings["patience"]:
            raise ValueError("Training continued after stopping rule")
        if row.val_mae < best - 1e-4:
            best, selected, bad = row.val_mae, row.epoch, 0
        else:
            bad += 1
        for value, initial in ((row.learning_rate, settings["backbone_learning_rate"]),
                               (row.head_learning_rate, settings["learning_rate"])):
            expected = settings["min_lr"] + .5 * (initial - settings["min_lr"]) * (1 + np.cos(np.pi * row.epoch / settings["epochs"]))
            if not np.isclose(value, expected, rtol=1e-9, atol=1e-12):
                raise ValueError("Two-group cosine schedule differs")
    if (selected != result["best_epoch"] or not np.isclose(best, metrics["mae"], rtol=1e-8, atol=1e-9)
            or result["epochs"] > settings["epochs"]
            or (result["epochs"] < settings["epochs"] and bad < settings["patience"])):
        raise ValueError("LR checkpoint selection/budget differs")
    return {"model_id": config["model"]["id"], "run_id": result["run_id"], "artifact": result["artifact"],
            "wandb_url": result["wandb_url"], "directory": str(directory),
            "best_epoch": selected, "completed_epochs": result["epochs"],
            "prediction_std": float(predictions.prediction.to_numpy(dtype=np.float64).std()),
            "prediction_unique": int(predictions.prediction.nunique()),
            "optimizer_updates": int(history.optimizer_steps.sum()), "amp_skips": int(history.amp_skipped_steps.sum()),
            "metrics": named_metrics(predictions.age_years, predictions.prediction)}
