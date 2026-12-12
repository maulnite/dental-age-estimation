"""Bounded fold-0 matched tail continuation, with explicit 45+ selection and fallback."""
import copy
import json
from pathlib import Path

import numpy as np
import pandas as pd

from .backbone_study import checked_payload
from .cross_validation import named_metrics
from .data import load_config
from .provenance import environment, file_hash
from .representation_study import SCOPE as BASE_SCOPE
from .training import lds_weights

ARMS = ["lds_only", "mild_tail"]
SCOPE = "guarded-tail-specialization-fold0"
SUMMARY_SCOPE = "matched-guarded-tail-specialization-screen"
GUARDS = {"max_mae_degradation": .25, "max_rmse_degradation": .4, "max_macro_degradation": .35,
    "max_r2_degradation": .08, "minimum_prediction_std": 3., "minimum_std_fraction_of_base": .6,
    "minimum_tail45_gain": .1}
METADATA = ["sample_id", "source", "age_years", "age_bin", "group_id", "cv_fold"]


def verify_spec(path, require_preflight=True):
    spec = load_config(path)
    for key in ["parent_representation", "parent_verification", "fusion_verification"]:
        if file_hash(spec[key]) != spec[key+"_sha256"]: raise ValueError("Frozen tail-screen parent changed")
    parent = load_config(spec["parent_representation"])
    expected = {"name": "stage08g1-tail-screen-v1", "output": "runs/stage08g1-tail-screen-v1", "seed": 20260903,
        "validation_fold": 0, "arms": ARMS, "new_training_jobs": 2, "continuation_epochs": 5,
        "backbone_learning_rate": 8e-6, "head_learning_rate": 8e-5, "minimum_lr": 5e-7,
        "batch_size": 16, "cpu_threads": 4, "num_workers": 2, "gpu_memory_fraction": .2,
        "minimum_free_gpu_mib": 12288, "concurrent_training_processes": 1, "guardrails": GUARDS,
        "tail_factor": {"midpoint": 45., "temperature": 7.5, "maximum": 1.6},
        "sampler_clip": [.2, 5.5], "selection_weights": {"mae": .25, "macro_mae": .15, "tail_45plus_macro_mae": .6},
        "selection_min_delta": 1e-4, "optimizer_reset": True, "scaler_reset": 65536.,
        "primary_comparison": ["mild_tail", "lds_only", "tail_45plus_macro_mae"], "bootstrap_draws": 1000,
        "bootstrap_minimum_valid_draws": 950, "gradcam_cases_per_age_bin": 2,
        "holdout_evaluated": False, "full_cv_automatic": False}
    if any(spec[k] != v for k, v in expected.items()) or spec["manifest_sha256"] != parent["manifest_sha256"]:
        raise ValueError("Only the frozen two-arm five-epoch single-seed fold-0 screen is permitted")
    for key in ["parent_verification", "fusion_verification"]:
        if not json.loads(Path(spec[key]).read_text())["all_passed"]: raise ValueError("Parent is not verified")
    audit = spec["legacy_audit"]
    if file_hash(audit["path"]) != audit["sha256"] or not json.loads(Path(audit["path"]).read_text())["all_passed"]:
        raise ValueError("Historical tail audit changed or failed")
    result, sums = checked_payload(spec["base"]["directory"], BASE_SCOPE)
    if (result["run_id"] != spec["base"]["run_id"] or result["artifact"] != spec["base"]["artifact"]
            or file_hash(Path(spec["base"]["directory"])/"checksums.json") != spec["base"]["checksums_sha256"]):
        raise ValueError("Original dual-view base identity differs")
    original = json.loads((Path(spec["base"]["directory"])/"config.json").read_text())
    if original["seed"] != 20260903 or original["validation_fold"] != 0 or original["representation"]["variant"] != "dualview_320":
        raise ValueError("Expected the original seed-20260903 fold-0 dual-view base")
    provenance = json.loads((Path(spec["base"]["directory"])/"provenance.json").read_text())
    if provenance["git"]["dirty"] or provenance["environment"]["packages"] != environment()["packages"]:
        raise ValueError("Base provenance/runtime differs")
    for name, digest in {**provenance["source_sha256"], **spec["source_sha256"]}.items():
        if file_hash(name) != digest: raise ValueError(f"Frozen tail source changed: {name}")
    if require_preflight:
        pin = spec["preflight"]
        if not pin or file_hash(pin["path"]) != pin["sha256"]: raise ValueError("Tail continuation preflight missing/changed")
        proof = json.loads(Path(pin["path"]).read_text())
        if (not proof["all_passed"] or proof["source_sha256"] != spec["source_sha256"]
                or proof["environment"]["packages"] != environment()["packages"]
                or proof["base_best_sha256"] != sums["best.pt"]): raise ValueError("Preflight recipe, base or environment differs")
    return spec, original


def resolved_config(path, arm, require_preflight=True):
    spec, original = verify_spec(path, require_preflight)
    if arm not in ARMS: raise ValueError("Unregistered tail arm")
    config = copy.deepcopy(original)
    config.update(name=f"stage08g1-{arm}", scope=SCOPE,
        reference="08G.1-harmonized-matched-continuation-screen",
        deviation="Reuse unchanged 08E uniform/MAE base; compare two matched five-epoch LDS continuations; explicit 45plus tail.")
    config["training"].update(epochs=5, patience=5, batch_size=16, num_workers=2,
        backbone_learning_rate=8e-6, learning_rate=8e-5, min_lr=5e-7, lds_sampling=True,
        selection="guarded_tail45", amp_init_scale=65536., cpu_threads=4, gpu_memory_fraction=.2)
    config["tail_specialization"] = {"arm": arm, "guardrails": GUARDS, "tail_factor": spec["tail_factor"],
        "sampler_clip": spec["sampler_clip"], "selection_weights": spec["selection_weights"],
        "selection_min_delta": spec["selection_min_delta"], "initialization": spec["base"]}
    config["research"].update(family=SCOPE, study=spec["name"], study_config=str(path), study_sha256=file_hash(path),
        changed_factors=["mild_tail_sampling_factor"], control=spec["base"],
        source_sha256={**config["research"]["source_sha256"], **spec["source_sha256"]})
    config["tracking"]["group"] = spec["name"]
    return config


def sampler_weights(ages, arm):
    if arm not in ARMS: raise ValueError("Unregistered sampler")
    ages = np.asarray(ages, dtype=np.float64)
    weights = lds_weights(ages)
    if arm == "mild_tail": weights *= 1+.6/(1+np.exp(-np.clip((ages-45.)/7.5, -30, 30)))
    return np.clip(weights/weights.mean(), .2, 5.5)


def guardrails(candidate, base):
    keys = ["mae", "rmse", "macro_mae", "r2", "prediction_std", "tail_45plus_macro_mae"]
    finite = all(candidate.get(k) is not None and np.isfinite(candidate[k]) for k in keys)
    return {"finite": bool(finite), "mae_ok": bool(finite and candidate["mae"] <= base["mae"]+.25),
        "rmse_ok": bool(finite and candidate["rmse"] <= base["rmse"]+.4),
        "macro_ok": bool(finite and candidate["macro_mae"] <= base["macro_mae"]+.35),
        "r2_ok": bool(finite and candidate["r2"] >= base["r2"]-.08),
        "pred_std_ok": bool(finite and candidate["prediction_std"] >= max(3., .6*base["prediction_std"]))}


def specialist_score(metrics):
    return float(.25*metrics["mae"]+.15*metrics["macro_mae"]+.6*metrics["tail_45plus_macro_mae"])


def choose_candidate(epoch_metrics, base):
    best_score, selected = float("inf"), 0
    for row in epoch_metrics:
        if all(guardrails(row, base).values()) and specialist_score(row) < best_score-1e-4:
            best_score, selected = specialist_score(row), int(row["epoch"])
    candidate = next((row for row in epoch_metrics if row["epoch"] == selected), None)
    accepted = candidate is not None and base["tail_45plus_macro_mae"]-candidate["tail_45plus_macro_mae"] >= .1
    return {"candidate_epoch": selected, "candidate_available": candidate is not None, "accepted": bool(accepted),
        "safe_epochs": sum(all(guardrails(row, base).values()) for row in epoch_metrics),
        "safe_and_tail_qualified_epochs": sum(all(guardrails(row, base).values()) and
            base["tail_45plus_macro_mae"]-row["tail_45plus_macro_mae"] >= .1 for row in epoch_metrics),
        "final_epoch": selected if accepted else 0, "reason": "safe_and_tail45_gain" if accepted else
        ("safe_but_insufficient_tail45_gain" if candidate is not None else "no_safe_candidate")}


def paired_comparisons(frame, predictions, seed=20260903, draws=1000):
    """Paired whole-group resampling for overall MAE and the observed 45+ bin macro."""
    y = frame.age_years.to_numpy(dtype=float)
    names = ["base", *ARMS]
    if list(predictions) != names: raise ValueError("Expected base plus the two guarded arms")
    _, group = np.unique(frame.group_id.astype(str), return_inverse=True)
    count = np.bincount(group)
    indices = np.random.default_rng(seed).integers(0, len(count), (draws, len(count)))
    overall, tail = {}, {}
    target_bins = [mask for mask in [(y >= 45)&(y < 60), y >= 60] if mask.any()]
    if not target_bins: raise ValueError("No observed 45+ validation bins")
    tail_counts = np.column_stack([np.bincount(group, weights=mask.astype(float), minlength=len(count)) for mask in target_bins])
    drawn_count = tail_counts[indices].sum(axis=1)
    valid = (drawn_count > 0).all(axis=1)
    if valid.sum() < 950: raise ValueError("Too few bootstrap draws retain all observed tail bins")
    for name, values in predictions.items():
        errors = np.abs(np.asarray(values)-y)
        if errors.shape != y.shape or not np.isfinite(errors).all(): raise ValueError("Invalid paired predictions")
        sums = np.bincount(group, weights=errors)
        overall[name] = sums[indices].sum(axis=1)/count[indices].sum(axis=1)
        sums = np.column_stack([np.bincount(group, weights=np.where(mask, errors, 0.), minlength=len(count)) for mask in target_bins])
        tail[name] = (sums[indices].sum(axis=1)[valid]/drawn_count[valid]).mean(axis=1)
    rows = []
    for candidate, reference in [(ARMS[1], ARMS[0]), (ARMS[0], "base"), (ARMS[1], "base")]:
        for metric, bootstrap, nvalid in [("tail_45plus_macro_mae", tail, int(valid.sum())), ("mae", overall, draws)]:
            delta = named_metrics(y, predictions[candidate])[metric]-named_metrics(y, predictions[reference])[metric]
            low, high = np.quantile(bootstrap[candidate]-bootstrap[reference], [.025, .975])
            rows.append({"candidate": candidate, "reference": reference, "metric": metric, "difference": float(delta),
                "conditional_ci95_low": float(low), "conditional_ci95_high": float(high), "bootstrap_draws": draws,
                "valid_draws": nvalid, "resampled_groups": len(count), "observed_tail_bins": len(target_bins),
                "role": "primary" if (candidate, reference, metric) == ("mild_tail", "lds_only", "tail_45plus_macro_mae") else "secondary",
                "multiplicity_adjusted": False})
    return rows
