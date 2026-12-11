"""Frozen four-variant, single-seed, fold-0 representation screening contracts."""
import copy
import json
from pathlib import Path
import numpy as np
import pandas as pd
from .backbone_study import checked_payload
from .convnext_lr import followup_config, validate_followup, verify_followup
from .cross_validation import _same_metrics, named_metrics, validate_predictions
from .data import load_config
from .metrics import regression_metrics
from .provenance import environment, file_hash
from .representation import CROP, VARIANTS

SCOPE = "representation-fold0-development"
MODEL = "convnext_tiny_dinov3"


def verify_spec(path, require_evidence=True):
    spec = load_config(path)
    parent, study = verify_followup(spec["parent_followup"])
    if file_hash(spec["parent_followup"]) != spec["parent_followup_sha256"]:
        raise ValueError("Frozen low-LR parent changed")
    if (spec["variants"] != VARIANTS or spec["new_variants"] != VARIANTS[1:] or spec["seed"] != 20260903
            or spec["validation_fold"] != 0 or spec["model_id"] != MODEL or spec["crop"] != CROP
            or spec["holdout_evaluated"] or spec["concurrent_training_processes"] != 1
            or spec["synchronized_dual_augmentation"] is not True or spec["bootstrap_draws"] != 1000):
        raise ValueError("Only the frozen four-variant single-seed screening is permitted")
    if not Path(spec["output"]).resolve().is_relative_to(Path.cwd().resolve()/"runs"):
        raise ValueError("Representation outputs must stay inside project runs/")
    if file_hash(spec["historical_reference"]) != spec["historical_reference_sha256"]:
        raise ValueError("Historical method reference changed")
    for name, digest in spec["source_sha256"].items():
        if file_hash(name) != digest:
            raise ValueError(f"Frozen representation source changed: {name}")
    config = followup_config(spec["parent_followup"], MODEL)
    if config["training"] != spec["training"] or config["training"]["batch_size"] != 16:
        raise ValueError("Common low-LR training recipe or physical batch changed")
    result, _ = checked_payload(spec["control"]["directory"], "convnext-lower-backbone-lr-development")
    if (result["run_id"] != spec["control"]["run_id"] or result["artifact"] != spec["control"]["artifact"]
            or file_hash(Path(spec["control"]["directory"])/"checksums.json") != spec["control"]["checksums_sha256"]):
        raise ValueError("Frozen stretch control identity changed")
    if require_evidence:
        for key in ["geometry_audit", "visual_review", "preflight"]:
            pin = spec[key]
            if not pin or file_hash(pin["path"]) != pin["sha256"]:
                raise ValueError(f"Missing representation evidence: {key}")
            proof = json.loads(Path(pin["path"]).read_text())
            if not proof["all_passed"] or proof["source_sha256"] != spec["source_sha256"] or proof["environment"]["packages"] != environment()["packages"]:
                raise ValueError("Representation evidence/source/runtime differs")
        if not json.loads(Path(spec["preflight"]["path"]).read_text())["remote_restore_sha256_match"]:
            raise ValueError("Preflight cloud bundle is not restored")
    return spec, config


def variant_config(path, variant, require_evidence=True):
    spec, config = verify_spec(path, require_evidence)
    if variant not in VARIANTS:
        raise ValueError("Unregistered representation")
    config = copy.deepcopy(config)
    config.pop("execution", None)
    config.update(name=f"representation-{variant}", reference="08C-harmonized-screening",
                  deviation="Frozen fold0, single seed, common low-LR recipe; historical geometry/fusion methods only.")
    config["image"].update(height=256 if variant.endswith("256") else 320, width=512 if variant.endswith("256") else 640)
    config["representation"] = {"variant": variant, "synchronized_dual_augmentation": True, "crop": spec["crop"]}
    config["research"].update(family="representation-screening", study=spec["name"], study_config=str(path),
                              study_sha256=file_hash(path), control=spec["control"],
                              source_sha256={**config["research"]["source_sha256"], **spec["source_sha256"]})
    config["tracking"]["group"] = spec["name"]
    return config


def validate_control(path, manifest, require_evidence=True):
    spec, original = verify_spec(path, require_evidence)
    record = validate_followup(spec["control"]["directory"], original, manifest)
    restored = Path("artifacts/restored")/record["run_id"]
    sums = json.loads((Path(spec["control"]["directory"])/"checksums.json").read_text())
    proof = json.loads((restored/"RESTORE_VERIFICATION.json").read_text())
    if not proof["all_sha256_match"] or proof["artifact"] != record["artifact"]:
        raise ValueError("Control cloud restore differs")
    for name, digest in sums.items():
        if file_hash(restored/name) != digest:
            raise ValueError("Restored control payload changed")
    return {**record, "variant": "stretch_256", "restored_payloads": len(sums)}

def validate_representation(directory, config, manifest):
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
    return {"variant": config["representation"]["variant"], "model_id": config["model"]["id"], "run_id": result["run_id"], "artifact": result["artifact"],
            "wandb_url": result["wandb_url"], "directory": str(directory),
            "best_epoch": selected, "completed_epochs": result["epochs"],
            "prediction_std": float(predictions.prediction.to_numpy(dtype=np.float64).std()),
            "prediction_unique": int(predictions.prediction.nunique()),
            "optimizer_updates": int(history.optimizer_steps.sum()), "amp_skips": int(history.amp_skipped_steps.sum()),
            "metrics": named_metrics(predictions.age_years, predictions.prediction)}
