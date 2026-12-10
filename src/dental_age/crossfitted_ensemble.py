"""Frozen two-model scalar-weight cross-fitting on existing development OOF inputs."""
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

from .backbone_reporting import paired_group_bootstrap
from .backbone_study import checked_payload
from .cross_validation import _same_metrics, named_metrics
from .data import load_config
from .fixed_ensemble import BLEND, MODELS, fixed_blend, load_inputs, verify_spec as verify_fixed
from .metrics import AGE_LABELS, age_bins
from .provenance import file_hash

SCOPE = "development-oof-crossfitted-scalar-ensemble"
METHODS = ["cf_mae", "cf_composite"]
OBJECTIVES = {"cf_mae": "mae", "cf_composite": "composite"}
GRID = np.linspace(0., 1., 101, dtype=np.float64)
COMPARISONS = [(method, reference) for method in METHODS for reference in [BLEND, *MODELS]]


def verify_spec(path):
    spec = load_config(path)
    fixed, _ = verify_fixed(spec["parent_fixed"])
    for field in ("parent_fixed", "parent_verification"):
        if file_hash(spec[field]) != spec[f"{field}_sha256"]:
            raise ValueError("Frozen fixed-blend parent evidence changed")
    inherited = ["parent_cv", "parent_cv_sha256", "prepared_dir", "manifest_sha256", "inputs", "models", "seed"]
    if any(spec[field] != fixed[field] for field in inherited):
        raise ValueError("Cross-fitting must reuse the exact matched base OOF inputs")
    expected = {"methods": METHODS, "folds": list(range(5)), "grid": {"start": 0., "stop": 1., "points": 101},
                "tie_rule": "first_exact_minimum_ascending_dinov3_weight", "fit_parameters": True,
                "composite_coefficients": [.5, .5], "cpu_threads": 4, "bootstrap_draws": 1000,
                "new_training_jobs": 0, "holdout_evaluated": False,
                "primary_comparison": list(COMPARISONS[0]),
                "planned_comparisons": [list(pair) for pair in COMPARISONS],
                "bootstrap_scope": "conditional_group_resampling_overall_mae_without_refitting",
                "global_full_oof_weight_fit": False, "prediction_clipping": False}
    if any(spec[field] != value for field, value in expected.items()):
        raise ValueError("Only the frozen two-objective, five-fold scalar search is permitted")
    if not Path(spec["output"]).resolve().is_relative_to(Path.cwd().resolve() / "runs"):
        raise ValueError("Cross-fitting output must remain inside project runs/")
    for name, digest in spec["source_sha256"].items():
        if file_hash(name) != digest:
            raise ValueError(f"Frozen cross-fitting source changed: {name}")
    return spec, fixed


def load_verified_inputs(spec, fixed):
    manifest, predictions, records = load_inputs(spec)
    directory = Path(fixed["output"])
    result, checksums = checked_payload(directory, "development-oof-fixed-ensemble")
    pin = spec["fixed_control"]
    if (result["run_id"] != pin["run_id"] or result["artifact"] != pin["artifact"]
            or file_hash(directory / "checksums.json") != pin["checksums_sha256"]):
        raise ValueError("Frozen 50/50 control identity changed")
    restored = Path("artifacts/restored") / result["run_id"]
    proof = json.loads((restored / "RESTORE_VERIFICATION.json").read_text())
    if (not proof["all_sha256_match"] or proof["artifact"] != result["artifact"]
            or json.loads((restored / "checksums.json").read_text()) != checksums):
        raise ValueError("Fixed-control restore proof differs")
    for name, digest in checksums.items():
        target = (restored / name).resolve()
        if not target.is_relative_to(restored.resolve()) or file_hash(target) != digest:
            raise ValueError("Restored fixed-control payload changed")
    control = pd.read_csv(directory / "oof_predictions.csv")
    metadata = ["sample_id", "age_years", "source", "age_bin", "group_id", "cv_fold"]
    for column in metadata:
        if not np.array_equal(control[column].to_numpy(), manifest[column].to_numpy()):
            raise ValueError("Fixed-control metadata differs from development manifest")
    for model in MODELS:
        if not np.allclose(control[f"prediction_{model}"], predictions[model], rtol=0, atol=1e-12):
            raise ValueError("Fixed-control base predictions changed")
    blend = fixed_blend(*(predictions[model] for model in MODELS))
    if (not np.allclose(control[f"prediction_{BLEND}"], blend, rtol=0, atol=1e-12)
            or not _same_metrics(named_metrics(manifest.age_years, blend), result["metrics"][BLEND])):
        raise ValueError("Frozen 50/50 control does not match its formula")
    records[BLEND] = {**pin, "directory": str(directory), "restored_payloads": len(checksums),
                      "restore_all_sha256_match": True, "metrics": result["metrics"][BLEND]}
    return manifest, predictions, records


def weight_curve(y, first, second):
    """All objective values use only the supplied meta-training rows."""
    y, first, second = (np.asarray(v, dtype=np.float64) for v in (y, first, second))
    if y.ndim != 1 or not len(y) or first.shape != y.shape or second.shape != y.shape:
        raise ValueError("Expected three equal nonempty one-dimensional vectors")
    if not all(np.isfinite(v).all() for v in (y, first, second)):
        raise ValueError("Nonfinite meta-training values")
    bins = np.asarray(age_bins(y).astype(object))
    if pd.isna(bins).any():
        raise ValueError("Ages must fall within the predefined nonnegative age bins")
    errors = np.abs(GRID[:, None] * first + (1. - GRID[:, None]) * second - y)
    mae = errors.mean(axis=1)
    macro = np.mean([errors[:, bins == label].mean(axis=1) for label in AGE_LABELS if (bins == label).any()], axis=0)
    return pd.DataFrame({"grid_index": np.arange(len(GRID)), "weight_dinov3": GRID,
                         "weight_imagenet": 1. - GRID, "mae": mae, "macro_mae": macro,
                         "composite": .5 * mae + .5 * macro})


def choose_weight(curve, objective):
    if objective not in OBJECTIVES.values():
        raise ValueError("Unknown frozen weight-selection objective")
    scores = curve[objective].to_numpy(dtype=np.float64)
    if len(scores) != 101 or not np.isfinite(scores).all():
        raise ValueError("Incomplete or nonfinite search curve")
    index = int(np.argmin(scores))  # First exact minimum; ascending grid, no tolerance.
    return {**curve.iloc[index].to_dict(), "grid_index": index,
            "exact_minimum_ties": int((scores == scores[index]).sum())}


def membership_hash(frame):
    records = frame[["sample_id", "group_id", "cv_fold"]].astype(str).to_dict("records")
    return hashlib.sha256(json.dumps(records, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def cross_fit(manifest, base_predictions):
    required = ["sample_id", "age_years", "source", "age_bin", "group_id", "cv_fold"]
    if (not set(required).issubset(manifest) or not len(manifest)
            or manifest[required].isna().any().any() or manifest.sample_id.duplicated().any()
            or set(manifest.cv_fold) != set(range(5))):
        raise ValueError("Incomplete, duplicate or invalid five-fold development cohort")
    if manifest.groupby("group_id").cv_fold.nunique().gt(1).any():
        raise ValueError("A near-duplicate group spans meta-training and held folds")
    y = manifest.age_years.to_numpy(dtype=np.float64)
    if (not np.isfinite(y).all() or not np.array_equal(np.asarray(age_bins(y).astype(object)), manifest.age_bin.to_numpy())):
        raise ValueError("Age labels differ from predefined bins")
    if set(base_predictions) != set(MODELS):
        raise ValueError("Only the two matched ConvNeXt inputs are permitted")
    first, second = (np.asarray(base_predictions[model], dtype=np.float64) for model in MODELS)
    blend = fixed_blend(first, second)
    if len(blend) != len(manifest):
        raise ValueError("Prediction and cohort lengths differ")
    values = {MODELS[0]: first, MODELS[1]: second, BLEND: blend,
              **{method: np.full(len(y), np.nan) for method in METHODS}}
    rows, curves, splits = [], [], []
    for fold in range(5):
        held = manifest.cv_fold.to_numpy() == fold
        train = ~held
        train_frame, held_frame = manifest.loc[train], manifest.loc[held]
        if set(train_frame.group_id) & set(held_frame.group_id):
            raise ValueError("Meta-training and held groups overlap")
        # Held labels are never passed into the weight curve or selector.
        curve = weight_curve(y[train], first[train], second[train])
        curves.append(curve.assign(held_fold=fold))
        split = {"held_fold": fold, "meta_train_n": int(train.sum()), "held_n": int(held.sum()),
                 "meta_train_groups": int(train_frame.group_id.nunique()), "held_groups": int(held_frame.group_id.nunique()),
                 "meta_train_membership_sha256": membership_hash(train_frame),
                 "held_membership_sha256": membership_hash(held_frame),
                 "meta_train_age_bin_counts": {label: int((train_frame.age_bin == label).sum()) for label in AGE_LABELS}}
        splits.append(split)
        for method, objective in OBJECTIVES.items():
            best = choose_weight(curve, objective)
            values[method][held] = best["weight_dinov3"] * first[held] + best["weight_imagenet"] * second[held]
            rows.append({"method": method, "held_fold": fold, "objective": objective, **best,
                         **{k: v for k, v in split.items() if k != "meta_train_age_bin_counts"}})
    frame = manifest[required].copy()
    for method, prediction in values.items():
        if not np.isfinite(prediction).all():
            raise ValueError("Missing cross-fitted predictions")
        frame[f"prediction_{method}"] = prediction
    return frame, rows, pd.concat(curves, ignore_index=True), splits


def analyze(manifest, base_predictions, seed=20260903, draws=1000):
    frame, weights, curves, splits = cross_fit(manifest, base_predictions)
    predictions = {name: frame[f"prediction_{name}"].to_numpy() for name in [*MODELS, BLEND, *METHODS]}
    y = manifest.age_years.to_numpy(dtype=np.float64)
    metrics = {name: named_metrics(y, values) for name, values in predictions.items()}
    for value in metrics.values():
        value["composite"] = .5 * value["mae"] + .5 * value["macro_mae"]
    comparisons, _, _ = paired_group_bootstrap(manifest, predictions, seed, draws)
    lookup = {(row["candidate"], row["reference"]): row for row in comparisons}
    bootstrap = [{**lookup[pair], "role": "primary" if i == 0 else "secondary",
                  "multiplicity_adjusted": False} for i, pair in enumerate(COMPARISONS)]
    folds, subgroups = [], []
    for name, values in predictions.items():
        for fold in range(5):
            mask = manifest.cv_fold.to_numpy() == fold
            folds.append({"method": name, "fold": fold, **named_metrics(y[mask], values[mask])})
        for column in ("source", "age_bin"):
            for value in manifest[column].drop_duplicates():
                mask = manifest[column].to_numpy() == value
                subgroups.append({"method": name, "group": column, "value": str(value),
                                  **named_metrics(y[mask], values[mask])})
    return {"predictions": frame, "weights": weights, "curves": curves, "splits": splits,
            "metrics": metrics, "bootstrap": bootstrap, "folds": folds, "subgroups": subgroups}
