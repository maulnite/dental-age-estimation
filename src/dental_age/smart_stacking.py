"""Stage 08B: fixed-budget calibration, predicted-age weights and learned gates."""
import json
from importlib.metadata import version
from pathlib import Path
import time
import warnings

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import HuberRegressor, LinearRegression, LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from .backbone_reporting import paired_group_bootstrap
from .cross_validation import _same_metrics, named_metrics
from .crossfitted_ensemble import membership_hash
from .data import load_config
from .fixed_ensemble import BLEND, MODELS, disagreement_bins
from .metrics import AGE_LABELS, age_bins
from .provenance import file_hash
from .three_model_ensemble import (EFF, MODELS_THREE, THREE, TWO, SCOPE as THREE_SCOPE,
                                 checked_restore, load_inputs as load_three, verify_spec as verify_three)

SEED = 20260903
SCOPE = "development-oof-smart-stacking"
METHODS = ["cf_affine", "cf_huber_calibration", "cf_ageaware_weight", "cf_logistic_gate", "cf_hgb_stacker", "cf_hgb_3model"]
FEATURES = ["prediction_dinov3", "prediction_imagenet", "predicted_mean", "signed_difference", "absolute_disagreement"]
COMPARISONS = [(m, BLEND) for m in METHODS] + [(m, THREE) for m in METHODS] + [(METHODS[-1], METHODS[-2])]
PRIMARY = ("cf_logistic_gate", BLEND)
GRID = np.linspace(0., 1., 101)


def meta_runtime():
    return {name: version(name) for name in ["joblib", "scipy", "threadpoolctl"]}


def estimator(method):
    if method == "cf_affine":
        return LinearRegression(n_jobs=1)
    if method == "cf_huber_calibration":
        return HuberRegressor(epsilon=1.35, alpha=1e-4, max_iter=1000)
    if method == "cf_logistic_gate":
        return make_pipeline(StandardScaler(), LogisticRegression(C=1., max_iter=2000, random_state=SEED, n_jobs=1))
    if method in ["cf_hgb_stacker", "cf_hgb_3model"]:
        return HistGradientBoostingRegressor(loss="absolute_error", learning_rate=.04, max_iter=250,
                    max_leaf_nodes=15, min_samples_leaf=30, l2_regularization=2.,
                    early_stopping=False, random_state=SEED)
    raise ValueError("Unknown sklearn meta method")


def frozen_parameters():
    parameters = {m: estimator(m).get_params() for m in METHODS if m not in ["cf_ageaware_weight", "cf_logistic_gate"]}
    parameters["cf_logistic_gate"] = {"scaler": StandardScaler().get_params(), "classifier": estimator("cf_logistic_gate")[-1].get_params()}
    parameters["cf_ageaware_weight"] = {"grid_points": 101, "min_bin_n": 40, "shrink_n": 100.,
        "boundaries": [10., 18., 30., 45., 60.], "shrink_target": "learned_meta_training_global_weight",
        "tie_rule": "first_exact_minimum_ascending_dinov3_weight"}
    return parameters


def verify_spec(path):
    spec = load_config(path)
    parent, previous, fixed = verify_three(spec["parent_three"])
    for field in ["parent_three", "parent_verification", "historical_reference"]:
        if file_hash(spec[field]) != spec[field+"_sha256"]:
            raise ValueError("Frozen 08B parent evidence changed")
    expected = {"methods": METHODS, "seed": SEED, "folds": list(range(5)), "parameters": frozen_parameters(),
                "features": FEATURES, "three_model_extra_feature": "prediction_efficientnet", "cpu_threads": 4,
                "bootstrap_draws": 1000, "new_training_jobs": 0, "meta_rule_fits": 30, "holdout_evaluated": False,
                "primary_comparison": list(PRIMARY), "planned_comparisons": [list(p) for p in COMPARISONS],
                "bootstrap_scope": "conditional_group_resampling_overall_mae_without_refitting",
                "prediction_clipping": False, "full_oof_refit": False,
                "gate_target_tie_rule": "imagenet_wins_exact_error_ties",
                "single_class_gate_rule": "constant_training_class_probability"}
    expected["meta_runtime"] = meta_runtime()
    if any(spec[k] != v for k, v in expected.items()) or spec["manifest_sha256"] != parent["manifest_sha256"]:
        raise ValueError("Only the frozen six-method 08B comparison is permitted")
    if not Path(spec["output"]).resolve().is_relative_to(Path.cwd().resolve() / "runs"):
        raise ValueError("08B outputs must remain inside project runs/")
    for name, digest in spec["source_sha256"].items():
        if file_hash(name) != digest:
            raise ValueError(f"Frozen 08B source changed: {name}")
    return spec, parent, previous, fixed


def load_inputs(spec, parent, previous, fixed):
    manifest, bases, controls, records = load_three(parent, previous, fixed)
    result, record = checked_restore(parent["output"], spec["three_model_control"], THREE_SCOPE)
    frame = pd.read_csv(Path(parent["output"]) / "oof_predictions.csv")
    for column in ["sample_id", "age_years", "source", "age_bin", "group_id", "cv_fold"]:
        if not np.array_equal(frame[column].to_numpy(), manifest[column].to_numpy()):
            raise ValueError("Three-model control membership changed")
    for name, values in {**bases, **controls}.items():
        if not np.allclose(frame[f"prediction_{name}"], values, rtol=0, atol=1e-12):
            raise ValueError("Three-model control uses different predictions")
    for name in [TWO, THREE]:
        values = frame[f"prediction_{name}"].to_numpy(dtype=float)
        actual = named_metrics(manifest.age_years, values)
        actual["composite"] = .5*(actual["mae"]+actual["macro_mae"])
        if not _same_metrics(actual, result["metrics"][name]):
            raise ValueError("Three-model control metrics changed")
        controls[name] = values
    records["three_model_simplex"] = record
    return manifest, bases, controls, records


def features(bases, include_efficientnet=False):
    """Only prediction arrays enter this API; targets/sites/groups cannot enter features."""
    first, second = [np.asarray(bases[name], dtype=float) for name in MODELS]
    if first.ndim != 1 or not len(first) or first.shape != second.shape:
        raise ValueError("Misaligned base prediction vectors")
    columns = [first, second, .5*(first+second), first-second, np.abs(first-second)]
    if include_efficientnet:
        third = np.asarray(bases[EFF], dtype=float)
        if third.shape != first.shape:
            raise ValueError("Misaligned EfficientNet predictions")
        columns.append(third)
    result = np.column_stack(columns)
    if not np.isfinite(result).all():
        raise ValueError("Nonfinite meta features")
    return result


def predicted_bins(mean):
    return np.searchsorted([10., 18., 30., 45., 60.], np.asarray(mean), side="right")


def search_weight(y, first, second):
    scores = np.abs(GRID[:, None]*first + (1-GRID[:, None])*second-y).mean(axis=1)
    index = int(np.argmin(scores))
    return float(GRID[index]), {"mae_curve": scores.tolist(), "grid_index": index,
                               "exact_minimum_ties": int((scores == scores[index]).sum())}


def fit_meta(method, train_bases, y):
    if method not in METHODS:
        raise ValueError("Unplanned meta method")
    x = features(train_bases, method == "cf_hgb_3model")
    y = np.asarray(y, dtype=float)
    if y.shape != (len(x),) or not np.isfinite(y).all():
        raise ValueError("Invalid meta-training targets")
    state = {"method": method, "seed": SEED, "feature_names": FEATURES + (["prediction_efficientnet"] if x.shape[1] == 6 else [])}
    details = {"method": method, "train_n": len(y)}
    if method == "cf_ageaware_weight":
        global_w, curve = search_weight(y, x[:, 0], x[:, 1])
        state.update(global_weight=global_w, bin_weights=[])
        details.update(global_weight=global_w, global_search=curve, bins=[])
        bins = predicted_bins(x[:, 2])
        for index, label in enumerate(AGE_LABELS):
            mask = bins == index
            n = int(mask.sum())
            raw, curve = search_weight(y[mask], x[mask, 0], x[mask, 1]) if n >= 40 else (global_w, None)
            shrink = n/(n+100.)
            final = shrink*raw + (1-shrink)*global_w
            state["bin_weights"].append(float(final))
            details["bins"].append({"predicted_age_bin": label, "n_meta_train": n, "raw_weight": raw,
                                    "shrink_fraction": shrink, "final_weight": final, "search": curve})
    else:
        model = estimator(method)
        if method == "cf_logistic_gate":
            target = (np.abs(x[:, 0]-y) < np.abs(x[:, 1]-y)).astype(int)
            details["training_dinov3_win_fraction"] = float(target.mean())
            if len(np.unique(target)) == 1:
                state["constant_probability"] = float(target[0])
                return state, {**details, "single_class_fallback": True, "warnings": []}
        else:
            target = y
        fit_x = x[:, 2:3] if method in ["cf_affine", "cf_huber_calibration"] else x
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            model.fit(fit_x, target)
        if any(issubclass(w.category, ConvergenceWarning) for w in caught):
            raise RuntimeError(f"Meta estimator failed to converge: {method}")
        details["warnings"] = [{"category": w.category.__name__, "message": str(w.message)} for w in caught]
        state["estimator"] = model
        if method == "cf_logistic_gate":
            details.update(scaler_mean=model[0].mean_.tolist(), scaler_scale=model[0].scale_.tolist(),
                           coefficients=model[-1].coef_.tolist(), intercept=model[-1].intercept_.tolist(),
                           n_iter=model[-1].n_iter_.tolist(), single_class_fallback=False)
        elif method in ["cf_affine", "cf_huber_calibration"]:
            details.update(slope=float(model.coef_[0]), intercept=float(model.intercept_))
            if method == "cf_huber_calibration":
                details.update(scale=float(model.scale_), n_iter=int(model.n_iter_))
        else:
            details.update(n_iter=int(model.n_iter_), early_stopping=bool(model.do_early_stopping_), random_state=model.random_state)
    return state, details


def predict_meta(state, bases):
    method = state["method"]
    x = features(bases, method == "cf_hgb_3model")
    if method == "cf_ageaware_weight":
        weight = np.asarray(state["bin_weights"])[predicted_bins(x[:, 2])]
        return weight*x[:, 0]+(1-weight)*x[:, 1]
    if method == "cf_logistic_gate":
        weight = (np.full(len(x), state["constant_probability"]) if "constant_probability" in state
                  else state["estimator"].predict_proba(x)[:, 1])
        return weight*x[:, 0]+(1-weight)*x[:, 1]
    return state["estimator"].predict(x[:, 2:3] if method in ["cf_affine", "cf_huber_calibration"] else x)


def cross_fit(manifest, bases):
    required = ["sample_id", "age_years", "source", "age_bin", "group_id", "cv_fold"]
    if (not set(required).issubset(manifest) or not len(manifest) or manifest[required].isna().any().any()
            or manifest.sample_id.duplicated().any() or set(manifest.cv_fold) != set(range(5))
            or manifest.groupby("group_id").cv_fold.nunique().gt(1).any() or set(bases) != set(MODELS_THREE)):
        raise ValueError("Invalid five-fold meta cohort or model inputs")
    features(bases, True)
    y = manifest.age_years.to_numpy(dtype=float)
    if (len(y) != len(features(bases)) or not np.isfinite(y).all()
            or not np.array_equal(np.asarray(age_bins(y).astype(object)), manifest.age_bin.to_numpy())):
        raise ValueError("Invalid ages, bins or prediction membership")
    predictions = {m: np.full(len(y), np.nan) for m in METHODS}
    states, details, splits = {}, [], []
    for fold in range(5):
        held = manifest.cv_fold.to_numpy() == fold
        train = ~held
        train_bases = {name: np.asarray(values)[train] for name, values in bases.items()}
        test_bases = {name: np.asarray(values)[held] for name, values in bases.items()}
        split = {"held_fold": fold, "meta_train_n": int(train.sum()), "held_n": int(held.sum()),
                 "meta_train_groups": int(manifest.loc[train, "group_id"].nunique()), "held_groups": int(manifest.loc[held, "group_id"].nunique()),
                 "meta_train_membership_sha256": membership_hash(manifest.loc[train]), "held_membership_sha256": membership_hash(manifest.loc[held])}
        splits.append(split)
        for method in METHODS:
            started = time.monotonic()
            state, record = fit_meta(method, train_bases, y[train])
            prediction = predict_meta(state, test_bases)
            if prediction.shape != y[held].shape or not np.isfinite(prediction).all():
                raise ValueError("Incomplete/nonfinite smart-stacking predictions")
            predictions[method][held] = prediction
            states[f"{method}/fold_{fold}"] = state
            details.append({**record, **split, "fit_predict_seconds": time.monotonic()-started})
    return predictions, states, details, splits


def analyze(manifest, bases, controls, seed=SEED, draws=1000):
    fitted, states, details, splits = cross_fit(manifest, bases)
    predictions = {**bases, **controls, **fitted}
    y = manifest.age_years.to_numpy(dtype=float)
    metrics, folds, subgroups, quartiles = {}, [], [], []
    bins = disagreement_bins(np.abs(bases[MODELS[0]]-bases[MODELS[1]]))
    for method, values in predictions.items():
        metrics[method] = named_metrics(y, values)
        metrics[method]["composite"] = .5*(metrics[method]["mae"]+metrics[method]["macro_mae"])
        for fold in range(5):
            mask = manifest.cv_fold.to_numpy() == fold
            folds.append({"method": method, "fold": fold, **named_metrics(y[mask], values[mask])})
        for column in ["source", "age_bin"]:
            for value in manifest[column].drop_duplicates():
                mask = manifest[column].to_numpy() == value
                subgroups.append({"method": method, "group": column, "value": str(value), **named_metrics(y[mask], values[mask])})
        for index in sorted(np.unique(bins)):
            mask = bins == index
            quartiles.append({"method": method, "quartile": f"Q{index+1}", "n": int(mask.sum()), "mae": float(np.abs(values[mask]-y[mask]).mean())})
    rows, _, _ = paired_group_bootstrap(manifest, predictions, seed, draws)
    lookup = {(r["candidate"], r["reference"]): r for r in rows}
    bootstrap = [{**lookup[pair], "role": "primary" if pair == PRIMARY else "secondary", "multiplicity_adjusted": False} for pair in COMPARISONS]
    frame = manifest[["sample_id", "age_years", "source", "age_bin", "group_id", "cv_fold"]].copy()
    for method, values in predictions.items():
        frame[f"prediction_{method}"] = values
    return {"predictions": frame, "states": states, "details": details, "splits": splits, "metrics": metrics,
            "folds": folds, "subgroups": subgroups, "bootstrap": bootstrap, "quartiles": quartiles}
