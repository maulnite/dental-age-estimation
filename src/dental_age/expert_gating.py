"""08D: grouped, cross-fitted routing between saved stretch and dual-view experts."""
import hashlib
import itertools
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold

from .backbone_reporting import paired_group_bootstrap
from .cross_validation import _same_metrics, named_metrics, validate_predictions
from .data import load_config
from .provenance import environment, file_hash
from .representation import VARIANTS
from .representation_study import (SCOPE as IMAGE_SCOPE, validate_control,
    validate_representation, variant_config, verify_spec as verify_representation)
from .three_model_ensemble import checked_restore

SEED = 20260903
SCOPE = "development-fold0-crossfitted-expert-gating"
METHODS = ["cf_global_weight", "cf_agebin_gate", "cf_sigmoid_gate", "cf_linear_gate"]
CONTROLS = ["stretch_256", "dualview_320", "fixed_50_50"]
PRIMARY = ("cf_sigmoid_gate", "cf_global_weight")
COMPARISONS = [(m, r) for m in METHODS[1:] for r in [METHODS[0], "fixed_50_50", "stretch_256", "dualview_320"]]
COMPARISONS += [(METHODS[0], r) for r in ["fixed_50_50", "stretch_256", "dualview_320"]]
METADATA = ["sample_id", "age_years", "source", "age_bin", "group_id", "cv_fold"]
BIN_LABELS = ["<18", "18–30", "30–45", "45–60", "60+"]


def frozen_parameters():
    return {
        "global_dual_weights": np.linspace(0., 1., 101).tolist(),
        "predicted_age_boundaries": [18., 30., 45., 60.],
        "agebin_min_n": 10, "agebin_shrink_n": 60.,
        "sigmoid_thresholds": list(range(30, 61)),
        "sigmoid_temperatures": [2., 3., 4., 5., 7.5, 10., 15., 20.],
        "sigmoid_max_dual_weights": [.5, .75, 1.], "sigmoid_clip": [-30., 30.],
        "linear_intercepts": [i/10 for i in range(-15, 6)],
        "linear_slopes": [i/200 for i in range(13)],
        "tie_rule": "first_exact_minimum_in_declared_grid_order",
    }


def verify_spec(path):
    spec = load_config(path)
    parent, _ = verify_representation(spec["parent_representation"])
    for key in ["parent_representation", "historical_reference"]:
        if file_hash(spec[key]) != spec[key+"_sha256"]:
            raise ValueError("Frozen 08D reference changed")
    expected = {"name": "stage08d-expert-gating-v1", "output": "runs/stage08d-expert-gating-v1",
        "prepared_dir": "data/processed/legacy-v2", "seed": SEED, "validation_fold": 0,
        "meta_folds": 5, "meta_splitter": "StratifiedGroupKFold", "meta_shuffle": True,
        "meta_strata": ["source", "age_bin"], "meta_group": "group_id",
        "methods": METHODS, "controls": CONTROLS, "parameters": frozen_parameters(),
        "gate_feature": "mean_of_stretch_and_dual_predictions", "objective": "mae",
        "primary_comparison": list(PRIMARY), "planned_comparisons": [list(p) for p in COMPARISONS],
        "meta_rule_fits": 20, "new_training_jobs": 0, "cpu_threads": 4,
        "bootstrap_draws": 1000, "holdout_evaluated": False, "full_data_refit": False,
        "prediction_clipping": False, "oracle_scope": "diagnostic_hard_endpoint_selection_only",
        "bootstrap_scope": "conditional_group_resampling_overall_mae_without_refitting"}
    if any(spec[k] != v for k, v in expected.items()) or spec["manifest_sha256"] != parent["manifest_sha256"]:
        raise ValueError("Only the frozen single-seed grouped 08D screening is permitted")
    if spec["input_summary"]["directory"] != str(Path(parent["output"])/"aggregate"):
        raise ValueError("08D must reuse the completed 08C summary")
    for name, digest in spec["source_sha256"].items():
        if file_hash(name) != digest:
            raise ValueError(f"Frozen 08D source changed: {name}")
    return spec, parent


def load_inputs(spec, parent):
    """Rehash all four model bundles and summary; never open radiographs or holdout."""
    manifest_path = Path(spec["prepared_dir"])/"development.csv"
    if file_hash(manifest_path) != spec["manifest_sha256"]:
        raise ValueError("Development manifest changed")
    manifest = pd.read_csv(manifest_path)
    if (len(manifest) != 1727 or manifest.sample_id.duplicated().any()
            or not manifest.role.eq("development").all()
            or manifest.groupby("group_id").cv_fold.nunique().gt(1).any()):
        raise ValueError("Invalid frozen development cohort")
    validation = manifest.loc[manifest.cv_fold == 0, METADATA].reset_index(drop=True)
    if len(validation) != 345:
        raise ValueError("08D requires the 345-row development fold 0")
    queue = json.loads((Path(parent["output"])/"status.json").read_text())
    if queue["status"] != "complete":
        raise ValueError("08C queue has not completed")
    pin = spec["input_summary"]
    _, summary_record = checked_restore(pin["directory"], pin, "representation-fold0-screening-summary")
    frame = pd.read_csv(Path(pin["directory"])/"validation_predictions.csv")
    for column in METADATA:
        if not np.array_equal(frame[column].to_numpy(), validation[column].to_numpy()):
            raise ValueError("08C summary membership changed")
    summary_metrics = json.loads((Path(pin["directory"])/"metrics.json").read_text())
    records = {"representation_summary": summary_record}
    predictions = {}
    for variant in VARIANTS:
        entry = queue["jobs"][variant]
        if entry["status"] != ("reused" if variant == "stretch_256" else "complete"):
            raise ValueError("Incomplete representation job")
        if variant == "stretch_256":
            record = validate_control(spec["parent_representation"], manifest)
            scope = "convnext-lower-backbone-lr-development"
        else:
            record = validate_representation(entry["result"]["directory"],
                variant_config(spec["parent_representation"], variant), manifest)
            scope = IMAGE_SCOPE
        directory = Path(record["directory"])
        _, restored = checked_restore(directory,
            {**record, "checksums_sha256": file_hash(directory/"checksums.json")}, scope)
        aligned = validate_predictions(pd.read_csv(directory/"validation_predictions.csv"), 0, manifest)
        values = aligned.prediction.to_numpy(dtype=float)
        if not np.allclose(values, frame[f"prediction_{variant}"], rtol=0, atol=1e-12):
            raise ValueError("08C summary differs from original saved model predictions")
        metrics = named_metrics(validation.age_years, values)
        metrics["composite"] = .5*(metrics["mae"]+metrics["macro_mae"])
        if not _same_metrics(metrics, summary_metrics[variant]):
            raise ValueError("08C summary metrics differ from original predictions")
        records[variant] = restored
        if variant in CONTROLS[:2]:
            predictions[variant] = values
    return validation, predictions, records


def membership_hash(frame):
    columns = ["sample_id", "group_id", "cv_fold", "meta_fold"]
    return hashlib.sha256(json.dumps(frame[columns].astype(str).to_dict("records"),
        sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def make_meta_folds(frame):
    if (not set(METADATA).issubset(frame) or frame[METADATA].isna().any().any()
            or frame.sample_id.duplicated().any() or not len(frame) or not frame.cv_fold.eq(0).all()):
        raise ValueError("Meta folds require unique, complete development fold-0 rows")
    frame = frame[METADATA].copy().reset_index(drop=True)
    splitter = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=SEED)
    frame["meta_fold"] = -1
    strata = frame.source.astype(str)+"|"+frame.age_bin.astype(str)
    for fold, (_, held) in enumerate(splitter.split(frame, strata, frame.group_id)):
        frame.loc[held, "meta_fold"] = fold
    if set(frame.meta_fold) != set(range(5)) or frame.groupby("group_id").meta_fold.nunique().gt(1).any():
        raise ValueError("Incomplete or group-leaking meta assignment")
    return frame


def vectors(first, second, target=None):
    first, second = [np.asarray(x, dtype=np.float64) for x in (first, second)]
    if first.ndim != 1 or not len(first) or first.shape != second.shape or not np.isfinite([first, second]).all():
        raise ValueError("Expected finite aligned expert prediction vectors")
    if target is not None:
        target = np.asarray(target, dtype=np.float64)
        if target.shape != first.shape or not np.isfinite(target).all() or (target < 0).any():
            raise ValueError("Invalid meta-training targets")
    return first, second, target


def candidates(method):
    params = frozen_parameters()
    if method == METHODS[0]:
        return [{"dual_weight": w} for w in params["global_dual_weights"]]
    if method == "cf_sigmoid_gate":
        return [dict(zip(["threshold", "temperature", "max_dual_weight"], values)) for values in
            itertools.product(params["sigmoid_thresholds"], params["sigmoid_temperatures"], params["sigmoid_max_dual_weights"])]
    if method == "cf_linear_gate":
        return [dict(zip(["intercept", "slope"], values)) for values in
            itertools.product(params["linear_intercepts"], params["linear_slopes"])]
    raise ValueError("Method has no global candidate grid")


def grid_weights(method, mean):
    grid = candidates(method)
    if method == METHODS[0]:
        return np.broadcast_to(np.array([p["dual_weight"] for p in grid])[:, None], (len(grid), len(mean)))
    if method == "cf_sigmoid_gate":
        t, temp, maximum = [np.array([p[k] for p in grid])[:, None] for k in ["threshold", "temperature", "max_dual_weight"]]
        return maximum/(1+np.exp(-np.clip((mean-t)/temp, -30, 30)))
    a, b = [np.array([p[k] for p in grid])[:, None] for k in ["intercept", "slope"]]
    return np.clip(a+b*mean, 0, 1)


def fit_rule(method, first, second, target):
    if method not in METHODS:
        raise ValueError("Unregistered gate")
    first, second, y = vectors(first, second, target)
    mean = (first+second)/2
    state = {"method": method, "seed": SEED}
    if method == "cf_agebin_gate":
        global_state, global_detail = fit_rule(METHODS[0], first, second, y)
        global_w = global_state["parameters"]["dual_weight"]
        bins = np.searchsorted([18, 30, 45, 60], mean, side="right")
        state.update(global_weight=global_w, bin_weights=[])
        details = {"global_search": global_detail, "bins": []}
        for index, label in enumerate(BIN_LABELS):
            mask = bins == index
            n = int(mask.sum())
            raw_state, search = fit_rule(METHODS[0], first[mask], second[mask], y[mask]) if n >= 10 else (global_state, None)
            raw = raw_state["parameters"]["dual_weight"]
            weight = n/(n+60.)*raw+60./(n+60.)*global_w
            state["bin_weights"].append(float(weight))
            details["bins"].append({"predicted_age_bin": label, "n_meta_train": n,
                "raw_weight": raw, "final_weight": float(weight), "search": search})
    else:
        weights = grid_weights(method, mean)
        scores = np.abs((1-weights)*first+weights*second-y).mean(axis=1)
        index = int(np.argmin(scores))
        state["parameters"] = candidates(method)[index]
        details = {"grid_index": index, "candidate_count": len(scores), "mae_curve": scores.tolist(),
            "exact_minimum_ties": int((scores == scores[index]).sum())}
    return state, details


def predict_rule(state, first, second):
    """Inference accepts predictions only; no labels, institution or patient metadata."""
    first, second, _ = vectors(first, second)
    mean = (first+second)/2
    method = state["method"]
    if method == "cf_agebin_gate":
        weight = np.asarray(state["bin_weights"])[np.searchsorted([18, 30, 45, 60], mean, side="right")]
    elif method == METHODS[0]:
        weight = np.full(len(mean), state["parameters"]["dual_weight"])
    elif method == "cf_sigmoid_gate":
        p = state["parameters"]
        weight = p["max_dual_weight"]/(1+np.exp(-np.clip((mean-p["threshold"])/p["temperature"], -30, 30)))
    elif method == "cf_linear_gate":
        p = state["parameters"]
        weight = np.clip(p["intercept"]+p["slope"]*mean, 0, 1)
    else:
        raise ValueError("Unknown gate state")
    if weight.shape != first.shape or not np.isfinite(weight).all() or ((weight < 0) | (weight > 1)).any():
        raise ValueError("Invalid dual-view weights")
    return (1-weight)*first+weight*second, weight


def cross_fit(frame, first, second):
    if (set(frame.meta_fold) != set(range(5)) or frame.groupby("group_id").meta_fold.nunique().gt(1).any()
            or frame.sample_id.duplicated().any() or not frame.cv_fold.eq(0).all()):
        raise ValueError("Invalid grouped meta folds")
    first, second, y = vectors(first, second, frame.age_years)
    predictions = {"stretch_256": first, "dualview_320": second, "fixed_50_50": (first+second)/2}
    weights = {method: np.full(len(y), np.nan) for method in METHODS}
    predictions.update({method: np.full(len(y), np.nan) for method in METHODS})
    states, details, splits = {}, [], []
    for fold in range(5):
        held = frame.meta_fold.to_numpy() == fold
        train = ~held
        split = {"held_meta_fold": fold, "meta_train_n": int(train.sum()), "held_n": int(held.sum()),
            "meta_train_groups": int(frame.loc[train, "group_id"].nunique()), "held_groups": int(frame.loc[held, "group_id"].nunique()),
            "meta_train_membership_sha256": membership_hash(frame.loc[train]), "held_membership_sha256": membership_hash(frame.loc[held])}
        splits.append(split)
        for method in METHODS:
            state, detail = fit_rule(method, first[train], second[train], y[train])
            prediction, weight = predict_rule(state, first[held], second[held])
            states[f"{method}/fold_{fold}"] = state
            details.append({"method": method, **split, "search": detail})
            predictions[method][held], weights[method][held] = prediction, weight
    if any(not np.isfinite(p).all() for p in predictions.values()):
        raise ValueError("Incomplete cross-fitted prediction vectors")
    return predictions, weights, states, details, splits


def analyze(frame, first, second):
    predictions, weights, states, details, splits = cross_fit(frame, first, second)
    y = frame.age_years.to_numpy(dtype=float)
    metrics, folds, subgroups, behavior = {}, [], [], []
    for method, values in predictions.items():
        metrics[method] = named_metrics(y, values)
        metrics[method]["composite"] = .5*(metrics[method]["mae"]+metrics[method]["macro_mae"])
        for fold in range(5):
            mask = frame.meta_fold.to_numpy() == fold
            folds.append({"method": method, "meta_fold": fold, **named_metrics(y[mask], values[mask])})
        for column in ["source", "age_bin"]:
            for value in frame[column].drop_duplicates():
                mask = frame[column].to_numpy() == value
                subgroups.append({"method": method, "group": column, "value": str(value), **named_metrics(y[mask], values[mask])})
    all_pairs, _, _ = paired_group_bootstrap(frame, predictions, SEED, 1000)
    lookup = {(row["candidate"], row["reference"]): row for row in all_pairs}
    bootstrap = [{**lookup[pair], "role": "primary" if pair == PRIMARY else "secondary", "multiplicity_adjusted": False}
        for pair in COMPARISONS]
    exported = frame.copy()
    for name, values in predictions.items():
        exported[f"prediction_{name}"] = values
    bins = np.searchsorted([18, 30, 45, 60], (first+second)/2, side="right")
    for name, values in weights.items():
        exported[f"dual_weight_{name}"] = values
        for index, label in enumerate(BIN_LABELS):
            mask = bins == index
            behavior.append({"method": name, "predicted_age_bin": label, "n": int(mask.sum()),
                "mean_dual_weight": float(values[mask].mean()) if mask.any() else None})
    oracle = np.where(np.abs(second-y) < np.abs(first-y), second, first)
    return {"predictions": exported, "metrics": metrics, "states": states, "details": details, "splits": splits,
        "folds": folds, "subgroups": subgroups, "bootstrap": bootstrap, "behavior": behavior,
        "oracle": {"scope": "nondeployable_hard_endpoint_selection_using_true_labels", "metrics": named_metrics(y, oracle)}}
