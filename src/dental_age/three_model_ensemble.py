"""Cross-fitted 0.05 simplex search, with a matched two-model boundary control."""
import json
from pathlib import Path

import numpy as np
import pandas as pd

from .backbone_reporting import paired_group_bootstrap
from .backbone_study import checked_payload
from .cross_validation import _same_metrics, named_metrics
from .crossfitted_ensemble import (METHODS as PREVIOUS_METHODS,
                                 load_verified_inputs, membership_hash, verify_spec as verify_two)
from .data import load_config
from .fixed_ensemble import BLEND, MODELS, align_oof
from .metrics import AGE_LABELS, age_bins
from .provenance import environment, file_hash

EFF = "efficientnet_b0_imagenet"
MODELS_THREE = [*MODELS, EFF]
TWO = "cf_two_mae_step05"
THREE = "cf_three_mae_step05"
METHODS = [TWO, THREE]
SCOPE = "development-oof-three-model-simplex"
COMPARISONS = [(THREE, ref) for ref in [TWO, BLEND, PREVIOUS_METHODS[0], MODELS[0]]]


def verify_spec(path):
    spec = load_config(path)
    parent, fixed = verify_two(spec["parent_crossfit"])
    for field in ["parent_crossfit", "parent_verification", "baseline_reuse", "baseline_source_proof", "historical_reference"]:
        if file_hash(spec[field]) != spec[field + "_sha256"]:
            raise ValueError("Frozen three-model parent evidence changed")
    expected = {"models": MODELS_THREE, "methods": METHODS, "seed": 20260903, "folds": list(range(5)),
                "simplex_denominator": 20, "simplex_candidates": 231, "two_model_candidates": 21,
                "objective": "mae", "tie_rule": "first_exact_minimum_ascending_dino_then_imagenet_integer_units",
                "new_training_jobs": 0, "holdout_evaluated": False, "cpu_threads": 4, "bootstrap_draws": 1000,
                "primary_comparison": list(COMPARISONS[0]), "planned_comparisons": [list(pair) for pair in COMPARISONS],
                "full_oof_refit": False, "prediction_clipping": False,
                "bootstrap_scope": "conditional_group_resampling_overall_mae_without_refitting"}
    if any(spec[k] != v for k, v in expected.items()):
        raise ValueError("Only the frozen three-model MAE simplex and matched boundary are permitted")
    if spec["manifest_sha256"] != parent["manifest_sha256"]:
        raise ValueError("Development manifest identity differs from the parent")
    if not Path(spec["output"]).resolve().is_relative_to(Path.cwd().resolve() / "runs"):
        raise ValueError("Output must remain inside project runs/")
    for name, digest in spec["source_sha256"].items():
        if file_hash(name) != digest:
            raise ValueError(f"Frozen three-model source changed: {name}")
    return spec, parent, fixed


def checked_restore(directory, pin, scope):
    directory = Path(directory)
    result, sums = checked_payload(directory, scope)
    if (result["run_id"] != pin["run_id"] or result["artifact"] != pin["artifact"]
            or file_hash(directory / "checksums.json") != pin["checksums_sha256"]):
        raise ValueError("Pinned bundle identity changed")
    restored = Path("artifacts/restored") / result["run_id"]
    proof = json.loads((restored / "RESTORE_VERIFICATION.json").read_text())
    if (not proof["all_sha256_match"] or proof["artifact"] != result["artifact"]
            or json.loads((restored / "checksums.json").read_text()) != sums):
        raise ValueError("Pinned restore proof changed")
    for name, digest in sums.items():
        target = (restored / name).resolve()
        if not target.is_relative_to(restored.resolve()) or file_hash(target) != digest:
            raise ValueError("Restored payload changed")
    return result, {**pin, "directory": str(directory), "restored_payloads": len(sums), "restore_all_sha256_match": True}


def load_inputs(spec, parent, fixed):
    manifest, bases, records = load_verified_inputs(parent, fixed)
    # Reuse the prior cross-fitted control outputs; never refit them in this family.
    directory = Path(parent["output"])
    previous, record = checked_restore(directory, spec["crossfit_control"], "development-oof-crossfitted-scalar-ensemble")
    frame = pd.read_csv(directory / "oof_predictions.csv")
    for col in ["sample_id", "age_years", "source", "age_bin", "group_id", "cv_fold"]:
        if not np.array_equal(frame[col].to_numpy(), manifest[col].to_numpy()):
            raise ValueError("Previous cross-fitted controls have changed membership")
    controls = {BLEND: frame[f"prediction_{BLEND}"].to_numpy(dtype=float)}
    for name in PREVIOUS_METHODS:
        values = frame[f"prediction_{name}"].to_numpy(dtype=float)
        actual = named_metrics(manifest.age_years, values)
        actual["composite"] = .5 * (actual["mae"] + actual["macro_mae"])
        if not _same_metrics(actual, previous["metrics"][name]):
            raise ValueError("Previous cross-fitting metrics changed")
        controls[name] = values
    for name in MODELS:
        if not np.allclose(frame[f"prediction_{name}"], bases[name], rtol=0, atol=1e-12):
            raise ValueError("Cross-fitting controls use different base predictions")
    records["two_model_crossfit"] = record
    pin = spec["efficientnet"]
    directory = Path(pin["directory"])
    _, record = checked_restore(directory, pin, "validation-selected-development-oof")
    if file_hash(directory / "oof_predictions.csv") != pin["oof_sha256"]:
        raise ValueError("EfficientNet prediction identity changed")
    provenance = json.loads((directory / "provenance.json").read_text())
    if (provenance["git"]["dirty"] or provenance["development_manifest_sha256"] != parent["manifest_sha256"]
            or provenance["environment"]["packages"] != environment()["packages"]):
        raise ValueError("EfficientNet OOF provenance differs")
    reuse = json.loads(Path(spec["baseline_reuse"]).read_text())
    if not reuse["all_five_folds_passed"] or not reuse["environment_unchanged"] or reuse["images"] != len(manifest):
        raise ValueError("EfficientNet reuse has not been established")
    aligned = align_oof(pd.read_csv(directory / "oof_predictions.csv"), manifest)
    stored = json.loads((directory / "metrics.json").read_text())
    actual = named_metrics(aligned.age_years, aligned.prediction)
    if not _same_metrics(actual, stored["model"]) or not _same_metrics(actual, reuse["metrics"]):
        raise ValueError("EfficientNet OOF metrics differ")
    fold_records = json.loads((directory / "input-runs.json").read_text())
    if sorted(r["fold"] for r in fold_records) != list(range(5)):
        raise ValueError("Incomplete EfficientNet fold lineage")
    for fold in fold_records:
        source = Path(fold["directory"])
        for name in ["config.json", "provenance.json", "validation_predictions.csv"]:
            if file_hash(source / name) != fold["checksums"][name]:
                raise ValueError("EfficientNet fold config, provenance or predictions changed")
        config = json.loads((source / "config.json").read_text())
        if config["seed"] != spec["seed"] or config["validation_fold"] != fold["fold"] or config["model"]["name"] != "efficientnet_b0":
            raise ValueError("EfficientNet training seed, model or fold differs")
        part = pd.read_csv(source / "validation_predictions.csv").set_index("sample_id")
        expected = aligned.loc[aligned.cv_fold == fold["fold"]]
        if len(part) != len(expected) or part.index.duplicated().any() or set(part.index) != set(expected.sample_id):
            raise ValueError("EfficientNet fold prediction membership differs")
        if not np.allclose(part.loc[expected.sample_id, "prediction"], expected.prediction, atol=1e-12, rtol=0):
            raise ValueError("EfficientNet aggregate differs from its fold outputs")
    bases[EFF] = aligned.prediction.to_numpy(dtype=float)
    records[EFF] = {**record, "metrics": actual, "training_seed": spec["seed"], "git": provenance["git"],
                    "verified_fold_configs_and_predictions": 5}
    return manifest, bases, controls, records


def simplex_grid():
    return np.array([(i/20, j/20, (20-i-j)/20) for i in range(21) for j in range(21-i)], dtype=np.float64)


def cross_fit(manifest, bases):
    # Share the frozen cohort validation contract; this function deliberately avoids
    # invoking the previous fitter, so only the two declared new searches are run.
    required = ["sample_id", "age_years", "source", "age_bin", "group_id", "cv_fold"]
    if (not set(required).issubset(manifest) or not len(manifest) or manifest[required].isna().any().any()
            or manifest.sample_id.duplicated().any() or set(manifest.cv_fold) != set(range(5))
            or manifest.groupby("group_id").cv_fold.nunique().gt(1).any()):
        raise ValueError("Invalid or overlapping five-fold cohort")
    y = manifest.age_years.to_numpy(dtype=float)
    if not np.isfinite(y).all() or not np.array_equal(np.asarray(age_bins(y).astype(object)), manifest.age_bin.to_numpy()):
        raise ValueError("Invalid target or age-bin labels")
    if set(bases) != set(MODELS_THREE):
        raise ValueError("Exactly three frozen model inputs required")
    arrays = [np.asarray(bases[name], dtype=np.float64) for name in MODELS_THREE]
    if any(a.shape != y.shape or not np.isfinite(a).all() for a in arrays):
        raise ValueError("Nonfinite or misaligned model predictions")
    grid = simplex_grid()
    predictions = {method: np.full(len(y), np.nan) for method in METHODS}
    rows, curves, splits = [], [], []
    for fold in range(5):
        held = manifest.cv_fold.to_numpy() == fold
        train = ~held
        a, b, c = [v[train] for v in arrays]
        errors = np.abs(grid[:, :1]*a + grid[:, 1:2]*b + grid[:, 2:3]*c - y[train])
        mae = errors.mean(axis=1)
        bins = manifest.loc[train, "age_bin"].to_numpy()
        macro = np.mean([errors[:, bins == label].mean(axis=1) for label in AGE_LABELS if (bins == label).any()], axis=0)
        curve = pd.DataFrame({"held_fold": fold, "grid_index": np.arange(len(grid)),
                              "weight_dinov3": grid[:, 0], "weight_imagenet": grid[:, 1], "weight_efficientnet": grid[:, 2],
                              "mae": mae, "macro_mae": macro, "composite": .5*(mae+macro)})
        curves.append(curve)
        split = {"held_fold": fold, "meta_train_n": int(train.sum()), "held_n": int(held.sum()),
                 "meta_train_groups": int(manifest.loc[train, "group_id"].nunique()),
                 "held_groups": int(manifest.loc[held, "group_id"].nunique()),
                 "meta_train_membership_sha256": membership_hash(manifest.loc[train]),
                 "held_membership_sha256": membership_hash(manifest.loc[held])}
        splits.append(split)
        for method in METHODS:
            candidates = np.flatnonzero(grid[:, 2] == 0) if method == TWO else np.arange(len(grid))
            index = int(candidates[np.argmin(mae[candidates])])
            weights = grid[index]
            predictions[method][held] = weights[0]*arrays[0][held] + weights[1]*arrays[1][held] + weights[2]*arrays[2][held]
            rows.append({"method": method, **split, **curve.iloc[index].to_dict(), "grid_index": index,
                         "exact_minimum_ties": int((mae[candidates] == mae[index]).sum()), "candidate_count": len(candidates)})
    return predictions, rows, pd.concat(curves, ignore_index=True), splits


def analyze(manifest, bases, controls, seed=20260903, draws=1000):
    fitted, weights, curves, splits = cross_fit(manifest, bases)
    predictions = {**bases, **controls, **fitted}
    y = manifest.age_years.to_numpy(dtype=float)
    metrics, folds, subgroups = {}, [], []
    for name, values in predictions.items():
        metrics[name] = named_metrics(y, values)
        metrics[name]["composite"] = .5*(metrics[name]["mae"]+metrics[name]["macro_mae"])
        for fold in range(5):
            mask = manifest.cv_fold.to_numpy() == fold
            folds.append({"method": name, "fold": fold, **named_metrics(y[mask], values[mask])})
        for column in ["source", "age_bin"]:
            for value in manifest[column].drop_duplicates():
                mask = manifest[column].to_numpy() == value
                subgroups.append({"method": name, "group": column, "value": str(value), **named_metrics(y[mask], values[mask])})
    comparisons, residual, absolute = paired_group_bootstrap(manifest, predictions, seed, draws)
    lookup = {(r["candidate"], r["reference"]): r for r in comparisons}
    bootstrap = [{**lookup[pair], "role": "primary" if i == 0 else "secondary", "multiplicity_adjusted": False}
                 for i, pair in enumerate(COMPARISONS)]
    frame = manifest[["sample_id", "age_years", "source", "age_bin", "group_id", "cv_fold"]].copy()
    for name, values in predictions.items():
        frame[f"prediction_{name}"] = values
    return {"predictions": frame, "metrics": metrics, "weights": weights, "curves": curves, "splits": splits,
            "folds": folds, "subgroups": subgroups, "bootstrap": bootstrap,
            "base_residual_correlation": residual.loc[MODELS_THREE, MODELS_THREE],
            "base_absolute_error_correlation": absolute.loc[MODELS_THREE, MODELS_THREE]}
