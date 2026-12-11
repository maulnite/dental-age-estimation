"""08F: four bounded global/dual fusion rules, fitted without directly held labels."""
import itertools
import json
from importlib.metadata import version
from pathlib import Path
import time
import warnings

import numpy as np
import pandas as pd
from scipy.special import expit
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from .backbone_reporting import paired_group_bootstrap
from .cross_validation import _same_metrics, named_metrics
from .crossfitted_ensemble import membership_hash
from .data import load_config, load_development
from .fixed_ensemble import disagreement_bins, load_inputs as load_global_inputs, safe_correlation
from .metrics import age_bins
from .provenance import environment, file_hash
from .representation_cv import DUAL, GATE as HISTORICAL, GD_BLEND as FIXED, GLOBAL, OOF_SCOPE, SUMMARY_SCOPE
from .three_model_ensemble import checked_restore

SEED = 20260903
SCOPE = "development-oof-global-dual-crossfitted-fusion"
METADATA = ["sample_id", "age_years", "source", "age_bin", "group_id", "cv_fold"]
CONSTANT, PIECEWISE, SIGMOID, LOGISTIC = "cf_constant_weight", "cf_piecewise_gate", "cf_capped_sigmoid", "cf_logistic_gate"
METHODS = [CONSTANT, PIECEWISE, SIGMOID, LOGISTIC]
CONTROLS = [GLOBAL, DUAL, FIXED, HISTORICAL]
FEATURES = ["global_prediction", "dual_prediction", "predicted_mean", "dual_minus_global", "absolute_disagreement"]
COMPARISONS = [(m, FIXED) for m in METHODS]+[(m, CONSTANT) for m in METHODS[1:]]+[(m, GLOBAL) for m in METHODS]
PRIMARY = (LOGISTIC, FIXED)
GRID = np.linspace(0., 1., 1001)
BOUNDARIES = [18., 30., 45., 60.]


def logistic_estimator():
    return make_pipeline(StandardScaler(), LogisticRegression(C=.2, class_weight="balanced",
        max_iter=2000, random_state=SEED, n_jobs=1))


def frozen_parameters():
    model = logistic_estimator()
    return {"constant_grid_points": 1001, "constant_grid_min": 0., "constant_grid_max": 1.,
        "predicted_age_boundaries": BOUNDARIES, "piecewise_min_n": 20, "piecewise_shrink_n": 100.,
        "sigmoid_thresholds": list(range(30, 61, 2)), "sigmoid_temperatures": [2., 4., 6., 10., 15., 20.],
        "sigmoid_min_weights": [0., .15, .25, .35, .45], "sigmoid_max_weights": [.5, .6, .7, .8, .9, 1.],
        "sigmoid_clip": [-30., 30.], "sigmoid_candidates": 2880,
        "grid_tie_rule": "first_exact_minimum_in_declared_candidate_order",
        "scaler": model[0].get_params(), "classifier": model[-1].get_params(),
        "logistic_target": "dual_has_strictly_smaller_absolute_error_global_wins_exact_ties",
        "single_class_fallback": "constant_meta_training_class_probability", "oracle_denominator_epsilon": 1e-8}


def meta_runtime():
    return {name: version(name) for name in ["scipy", "threadpoolctl"]}


def verify_spec(path):
    spec = load_config(path)
    for key in ["parent_representation", "parent_verification", "historical_reference"]:
        if file_hash(spec[key]) != spec[key+"_sha256"]:
            raise ValueError("Frozen 08F parent evidence changed")
    parent = load_config(spec["parent_representation"])
    proof = json.loads(Path(spec["parent_verification"]).read_text())
    expected = {"name": "stage08f-dual-fusion-v1", "output": "runs/stage08f-dual-fusion-v1", "seed": SEED,
        "folds": list(range(5)), "methods": METHODS, "controls": CONTROLS, "features": FEATURES,
        "parameters": frozen_parameters(), "meta_runtime": meta_runtime(), "cpu_threads": 4,
        "meta_rule_fits": 20, "new_training_jobs": 0, "holdout_evaluated": False, "full_oof_refit": False,
        "bootstrap_draws": 1000, "bootstrap_scope": "conditional_group_resampling_overall_mae_without_refitting",
        "prediction_clipping": False, "primary_comparison": list(PRIMARY),
        "planned_comparisons": [list(p) for p in COMPARISONS], "oracle_scope": "label_informed_diagnostic_only_never_deployable"}
    if any(spec[k] != v for k, v in expected.items()):
        raise ValueError("Only the frozen four-method single-seed 08F study is permitted")
    if (not proof["all_passed"] or proof["run_id"] != spec["input_summary"]["run_id"]
            or proof["manifest_sha256"] != spec["manifest_sha256"] or spec["manifest_sha256"] != parent["manifest_sha256"]
            or proof["source_sha256"] != parent["source_sha256"] or spec["prepared_dir"] != parent["prepared_dir"]):
        raise ValueError("08E verification, membership or scientific sources differ")
    if (Path(spec["input_summary"]["directory"]) != Path(parent["output"])/"aggregate"
            or Path(spec["input_dual_oof"]["directory"]) != Path(parent["output"])/"aggregates"/DUAL):
        raise ValueError("Only the completed 08E summary and dual OOF may be used")
    for name, digest in {**parent["source_sha256"], **spec["source_sha256"]}.items():
        if file_hash(name) != digest:
            raise ValueError(f"Frozen fusion source changed: {name}")
    return spec, parent


def load_inputs(spec, parent):
    manifest, _, _ = load_development(spec["prepared_dir"], verify_images=False)
    if len(manifest) != 1727 or file_hash(Path(spec["prepared_dir"])/"development.csv") != spec["manifest_sha256"]:
        raise ValueError("08F development cohort changed")
    global_spec = load_config(parent["parent_global"])
    if file_hash(parent["parent_global"]) != parent["parent_global_sha256"]:
        raise ValueError("Frozen global OOF specification differs")
    global_manifest, bases, records = load_global_inputs(global_spec)
    if not manifest[METADATA].equals(global_manifest[METADATA]):
        raise ValueError("Global OOF metadata differs")
    pin = spec["input_summary"]
    directory = Path(pin["directory"])
    _, record = checked_restore(directory, pin, SUMMARY_SCOPE)
    records["representation_summary"] = record
    provenance = json.loads((directory/"provenance.json").read_text())
    if (provenance["git"]["dirty"] or provenance["spec_sha256"] != spec["parent_representation_sha256"]
            or provenance["environment"]["packages"] != environment()["packages"]):
        raise ValueError("08E summary provenance or runtime differs")
    frame = pd.read_csv(directory/"oof_predictions.csv")
    for col in METADATA:
        if not np.array_equal(frame[col], manifest[col]):
            raise ValueError("08E summary membership differs")
    dual_pin = spec["input_dual_oof"]
    _, record = checked_restore(dual_pin["directory"], dual_pin, OOF_SCOPE)
    records["dual_oof"] = record
    dual_provenance = json.loads((Path(dual_pin["directory"])/"provenance.json").read_text())
    if (dual_provenance["git"]["dirty"] or dual_provenance["manifest_sha256"] != spec["manifest_sha256"]
            or dual_provenance["spec_sha256"] != spec["parent_representation_sha256"]
            or dual_provenance["environment"]["packages"] != environment()["packages"]):
        raise ValueError("Dual OOF source, data or runtime provenance differs")
    dual = pd.read_csv(Path(dual_pin["directory"])/"oof_predictions.csv")
    for col in METADATA:
        if not np.array_equal(dual[col], manifest[col]):
            raise ValueError("Dual OOF membership differs")
    g = .5*bases["convnext_tiny_dinov3"]+.5*bases["convnext_tiny_imagenet"]
    d = dual.prediction.to_numpy(dtype=float)
    historical_weight = expit(np.clip(((g+d)/2-45)/2, -30, 30))
    expected = {GLOBAL: g, DUAL: d, FIXED: .5*g+.5*d, HISTORICAL: (1-historical_weight)*g+historical_weight*d}
    saved = json.loads((directory/"metrics.json").read_text())
    for name, values in expected.items():
        if not np.allclose(frame[f"prediction_{name}"], values, rtol=0, atol=1e-12):
            raise ValueError("08E control differs from independently reconstructed OOF inputs")
        metrics = named_metrics(manifest.age_years, values)
        metrics["composite"] = .5*(metrics["mae"]+metrics["macro_mae"])
        if not _same_metrics(metrics, saved[name]):
            raise ValueError("08E control metrics differ")
    return manifest, expected, records


def features(global_prediction, dual_prediction):
    g, d = [np.asarray(x, dtype=np.float64) for x in [global_prediction, dual_prediction]]
    if g.ndim != 1 or not len(g) or d.shape != g.shape or not np.isfinite([g, d]).all():
        raise ValueError("Expected two aligned finite prediction vectors")
    return np.column_stack([g, d, .5*(g+d), d-g, np.abs(d-g)])


def sigmoid_candidates():
    p = frozen_parameters()
    return [dict(zip(["threshold", "temperature", "min_weight", "max_weight"], row)) for row in itertools.product(
        p["sigmoid_thresholds"], p["sigmoid_temperatures"], p["sigmoid_min_weights"], p["sigmoid_max_weights"]) if row[3] >= row[2]]


def select_weight(g, d, y):
    scores = np.abs((1-GRID[:, None])*g+GRID[:, None]*d-y).mean(axis=1)
    index = int(np.argmin(scores))
    return float(GRID[index]), {"mae_curve": scores.tolist(), "grid_index": index,
        "candidate_count": len(scores), "exact_minimum_ties": int((scores == scores[index]).sum())}


def fit_rule(method, global_prediction, dual_prediction, y):
    x = features(global_prediction, dual_prediction)
    g, d, proxy = x[:, 0], x[:, 1], x[:, 2]
    y = np.asarray(y, dtype=np.float64)
    if method not in METHODS or y.shape != g.shape or not np.isfinite(y).all():
        raise ValueError("Invalid registered rule or meta-training targets")
    state = {"method": method, "seed": SEED, "feature_names": FEATURES}
    details = {"method": method, "train_n": len(y)}
    if method in [CONSTANT, PIECEWISE]:
        weight, search = select_weight(g, d, y)
        state["dual_weight"] = weight
        details["global_search"] = search
        if method == PIECEWISE:
            bins = np.digitize(proxy, BOUNDARIES, right=False)
            state["bin_weights"], details["bins"] = [], []
            for index in range(5):
                mask = bins == index
                n = int(mask.sum())
                raw, search = select_weight(g[mask], d[mask], y[mask]) if n >= 20 else (weight, None)
                fraction = n/(n+100.)
                final = fraction*raw+(1-fraction)*weight
                state["bin_weights"].append(float(final))
                details["bins"].append({"n_meta_train": n, "raw_weight": raw, "final_weight": final, "search": search})
    elif method == SIGMOID:
        candidates, scores = sigmoid_candidates(), []
        for p in candidates:
            weight = p["min_weight"]+(p["max_weight"]-p["min_weight"])*expit(np.clip((proxy-p["threshold"])/p["temperature"], -30, 30))
            scores.append(float(np.abs((1-weight)*g+weight*d-y).mean()))
        index = int(np.argmin(scores))
        state["parameters"] = candidates[index]
        details["search"] = {"mae_curve": scores, "grid_index": index, "candidate_count": len(scores),
            "exact_minimum_ties": sum(s == scores[index] for s in scores)}
    else:
        target = (np.abs(d-y) < np.abs(g-y)).astype(int)
        details["dual_win_fraction_meta_train"] = float(target.mean())
        if len(np.unique(target)) == 1:
            state["constant_probability"] = float(target[0])
            details.update(single_class_fallback=True, warnings=[])
        else:
            model = logistic_estimator()
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always")
                model.fit(x, target)
            if any(issubclass(w.category, ConvergenceWarning) for w in caught):
                raise RuntimeError("Logistic fusion failed to converge")
            state.update(scaler_mean=model[0].mean_.tolist(), scaler_scale=model[0].scale_.tolist(),
                coefficients=model[-1].coef_[0].tolist(), intercept=float(model[-1].intercept_[0]),
                classes=model[-1].classes_.tolist(), n_iter=model[-1].n_iter_.tolist())
            if state["classes"] != [0, 1]:
                raise ValueError("Unexpected logistic class order")
            details.update(single_class_fallback=False, warnings=[{"category": w.category.__name__, "message": str(w.message)} for w in caught])
            _, replay = predict_rule(state, g, d)
            if not np.allclose(replay, model.predict_proba(x)[:, 1], rtol=0, atol=1e-12):
                raise ValueError("Portable JSON logistic rule does not replay sklearn")
    return state, details


def predict_rule(state, global_prediction, dual_prediction):
    x = features(global_prediction, dual_prediction)
    g, d, proxy = x[:, 0], x[:, 1], x[:, 2]
    method = state["method"]
    if method == CONSTANT:
        weight = np.full(len(g), state["dual_weight"])
    elif method == PIECEWISE:
        weight = np.asarray(state["bin_weights"])[np.digitize(proxy, BOUNDARIES, right=False)]
    elif method == SIGMOID:
        p = state["parameters"]
        weight = p["min_weight"]+(p["max_weight"]-p["min_weight"])*expit(np.clip((proxy-p["threshold"])/p["temperature"], -30, 30))
    elif method == LOGISTIC:
        weight = (np.full(len(g), state["constant_probability"]) if "constant_probability" in state else
            expit(((x-np.asarray(state["scaler_mean"]))/np.asarray(state["scaler_scale"]))@np.asarray(state["coefficients"])+state["intercept"]))
    else:
        raise ValueError("Unregistered fusion rule")
    if not np.isfinite(weight).all() or (weight < 0).any() or (weight > 1).any():
        raise ValueError("Nonfinite or unbounded fusion weights")
    return (1-weight)*g+weight*d, weight


def cross_fit(manifest, global_prediction, dual_prediction):
    if (not set(METADATA).issubset(manifest) or not len(manifest) or manifest[METADATA].isna().any().any()
            or manifest.sample_id.duplicated().any() or set(manifest.cv_fold) != set(range(5))
            or manifest.groupby("group_id").cv_fold.nunique().gt(1).any()):
        raise ValueError("Invalid or overlapping frozen five-fold cohort")
    x = features(global_prediction, dual_prediction)
    y = manifest.age_years.to_numpy(dtype=float)
    if (len(y) != len(x) or not np.isfinite(y).all()
            or not np.array_equal(np.asarray(age_bins(y).astype(object)), manifest.age_bin.to_numpy())):
        raise ValueError("Invalid age labels, bins or prediction membership")
    predictions = {m: np.full(len(y), np.nan) for m in METHODS}
    weights = {m: np.full(len(y), np.nan) for m in METHODS}
    states, details, splits = {}, [], []
    for fold in range(5):
        held = manifest.cv_fold.to_numpy() == fold
        train = ~held
        split = {"held_fold": fold, "meta_train_n": int(train.sum()), "held_n": int(held.sum()),
            "meta_train_groups": int(manifest.loc[train, "group_id"].nunique()), "held_groups": int(manifest.loc[held, "group_id"].nunique()),
            "meta_train_membership_sha256": membership_hash(manifest.loc[train]), "held_membership_sha256": membership_hash(manifest.loc[held])}
        splits.append(split)
        for method in METHODS:
            started = time.monotonic()
            state, detail = fit_rule(method, x[train, 0], x[train, 1], y[train])
            prediction, weight = predict_rule(state, x[held, 0], x[held, 1])
            if prediction.shape != y[held].shape or not np.isfinite(prediction).all():
                raise ValueError("Incomplete/nonfinite fusion predictions")
            predictions[method][held], weights[method][held] = prediction, weight
            states[f"{method}/fold_{fold}"] = state
            details.append({**detail, **split, "fit_predict_seconds": time.monotonic()-started})
    return predictions, weights, states, details, splits


def analyze(manifest, controls):
    g, d = controls[GLOBAL], controls[DUAL]
    fitted, weights, states, details, splits = cross_fit(manifest, g, d)
    predictions = {**controls, **fitted}
    y = manifest.age_years.to_numpy(dtype=float)
    metrics, folds, subgroups, quartiles, behavior = {}, [], [], [], []
    bins = disagreement_bins(np.abs(d-g))
    proxy_bins = np.digitize((g+d)/2, BOUNDARIES, right=False)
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
    for method, weight in weights.items():
        for index in range(5):
            mask = proxy_bins == index
            behavior.append({"method": method, "proxy_bin": index, "n": int(mask.sum()),
                "mean_dual_weight": float(weight[mask].mean()) if mask.any() else None})
    rows, _, _ = paired_group_bootstrap(manifest, predictions, SEED, 1000)
    lookup = {(r["candidate"], r["reference"]): r for r in rows}
    comparisons = [{**lookup[p], "role": "primary" if p == PRIMARY else "secondary", "multiplicity_adjusted": False} for p in COMPARISONS]
    hard = np.where(np.abs(d-y) < np.abs(g-y), d, g)
    denominator = d-g
    weight = np.zeros(len(y))
    mask = np.abs(denominator) > 1e-8
    weight[mask] = (y[mask]-g[mask])/denominator[mask]
    weight = np.clip(weight, 0, 1)
    oracle = {"scope": "label_informed_diagnostic_only_never_deployable", "hard_endpoint": named_metrics(y, hard),
        "continuous_convex": named_metrics(y, (1-weight)*g+weight*d)}
    first_error, second_error = np.abs(g-y), np.abs(d-y)
    expert = {"global_win_fraction": float((first_error < second_error).mean()),
        "dual_win_fraction": float((second_error < first_error).mean()), "exact_tie_fraction": float((first_error == second_error).mean()),
        "mean_absolute_disagreement": float(np.abs(d-g).mean()), "median_absolute_disagreement": float(np.median(np.abs(d-g))),
        "residual_correlation": safe_correlation(g-y, d-y),
        "absolute_error_correlation": safe_correlation(first_error, second_error)}
    frame = manifest[METADATA].copy()
    for method, values in predictions.items(): frame[f"prediction_{method}"] = values
    for method, values in weights.items(): frame[f"dual_weight_{method}"] = values
    return {"predictions": frame, "metrics": metrics, "folds": folds, "subgroups": subgroups,
        "quartiles": quartiles, "behavior": behavior, "bootstrap": comparisons, "oracle": oracle,
        "expert": expert, "states": states, "details": details, "splits": splits}
