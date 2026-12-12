"""Bounded source-only cross-site screening; target scoring never selects a model."""
import copy
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

from .backbones import weight_record
from .cross_validation import named_metrics
from .data import load_config
from .metrics import AGE_LABELS
from .provenance import environment, file_hash

DIRECTIONS = {"fkg_to_iium": ("fkg_ub", "iium"), "iium_to_fkg": ("iium", "fkg_ub")}
METADATA = ["sample_id", "source", "age_years", "age_bin", "group_id", "cv_fold"]
SCOPE = "source-only-cross-site-fold0"
SUMMARY = "bidirectional-cross-site-screen"
COUNTS = {"fkg_to_iium": [308, 75, 270], "iium_to_fkg": [1074, 270, 75]}


def partitions(frame, direction):
    if direction not in DIRECTIONS: raise ValueError("Unregistered cross-site direction")
    if frame.sample_id.duplicated().any() or not set(frame.source).issubset({"fkg_ub", "iium"}):
        raise ValueError("Invalid cross-site cohort")
    if "role" in frame and not frame.role.eq("development").all(): raise ValueError("Development rows only")
    if "outer_fold" in frame and frame.outer_fold.eq(0).any(): raise ValueError("Historical holdout excluded")
    source, target = DIRECTIONS[direction]
    parts = [frame.loc[frame.source.eq(source)&frame.cv_fold.ne(0)].copy(),
        frame.loc[frame.source.eq(source)&frame.cv_fold.eq(0)].copy(),
        frame.loc[frame.source.eq(target)&frame.cv_fold.eq(0)].copy()]
    if any(p.empty for p in parts): raise ValueError("Empty cross-site partition")
    for i, a in enumerate(parts):
        for b in parts[i+1:]:
            if set(a.group_id)&set(b.group_id): raise ValueError("Source/target group overlap")
    return tuple(parts)


def source_standardization(train):
    value = {"mean": float(train.age_years.mean()), "std": float(train.age_years.std(ddof=1))}
    if not np.isfinite(list(value.values())).all() or value["std"] <= 0: raise ValueError("Invalid source-training ages")
    return value


def membership(frame):
    return hashlib.sha256(frame[METADATA].to_csv(index=False).encode()).hexdigest()


def split_audit(frame):
    audit = {}
    for direction in DIRECTIONS:
        train, val, target = partitions(frame, direction)
        common = set(train.age_bin)&set(val.age_bin)&set(target.age_bin)
        record = {"source": DIRECTIONS[direction][0], "target": DIRECTIONS[direction][1],
            "source_training_standardization": source_standardization(train), "source_training_median": float(train.age_years.median()),
            "common_observed_age_bins": [b for b in AGE_LABELS if b in common], "partitions": {}}
        for name, part in zip(["train", "source_validation", "target"], [train, val, target]):
            record["partitions"][name] = {"n": len(part), "groups": int(part.group_id.nunique()), "membership_sha256": membership(part),
                "minimum_age": float(part.age_years.min()), "maximum_age": float(part.age_years.max()),
                "age_bins": {b: int(part.age_bin.eq(b).sum()) for b in AGE_LABELS},
                "outside_source_training_age_range": int((part.age_years.lt(train.age_years.min())|part.age_years.gt(train.age_years.max())).sum())}
        audit[direction] = record
    return audit


def verify_spec(path, require_preflight=True):
    spec = load_config(path)
    expected = {"name": "stage03-cross-site-dualview-v1", "output": "runs/stage03-cross-site-dualview-v1",
        "seed": 20260903, "validation_fold": 0, "directions": list(DIRECTIONS), "new_training_jobs": 2,
        "source_counts": COUNTS, "epochs": 20, "patience": 5, "selection": "source_validation_mae",
        "target_inference_after_selection_only": True, "initialization": "original_external_pretrained_weights",
        "batch_size": 16, "cpu_threads": 4, "num_workers": 2, "gpu_memory_fraction": .2,
        "minimum_free_gpu_mib": 12288, "concurrent_training_processes": 1, "bootstrap_draws": 1000,
        "bootstrap_minimum_valid_draws": 950, "primary_metric": "target_macro_mae_minus_source_median",
        "additional_training_seeds": False, "automatic_full_cv": False, "holdout_evaluated": False}
    if any(spec[k] != v for k, v in expected.items()): raise ValueError("Only the frozen two-direction source-only screen is permitted")
    for key in ["template", "weights_manifest", "historical_reference", "parent_verification", "tail_verification", "policy"]:
        if file_hash(spec[key]) != spec[key+"_sha256"]: raise ValueError("Frozen cross-site input changed: "+key)
    for key in ["parent_verification", "tail_verification"]:
        if not json.loads(Path(spec[key]).read_text())["all_passed"]: raise ValueError("Unverified parent")
    template = json.loads(Path(spec["template"]).read_text())
    if template["seed"] != 20260903 or template["representation"]["variant"] != "dualview_320" or template["model"]["id"] != "convnext_tiny_dinov3":
        raise ValueError("Expected frozen dual-view architecture template")
    if template["model"]["weights_manifest"] != spec["weights_manifest"]:
        raise ValueError("Pretrained weight manifest differs from the model recipe")
    settings = template["training"]
    required_training = {"epochs": 20, "patience": 5, "batch_size": 16, "num_workers": 2,
        "learning_rate": 2e-4, "backbone_learning_rate": 3e-5, "min_lr": 1e-6,
        "weight_decay": 1e-4, "huber_delta": 5., "clip_grad_norm": 5., "lds_sampling": False,
        "selection": "mae", "amp": True, "deterministic": True, "cpu_threads": 4, "gpu_memory_fraction": .2}
    if any(settings[k] != v for k, v in required_training.items()): raise ValueError("Frozen source-only recipe changed")
    manifest = Path(template["data"]["prepared_dir"])/"development.csv"
    if file_hash(manifest) != spec["manifest_sha256"]: raise ValueError("Development membership changed")
    frame = pd.read_csv(manifest)
    for d in DIRECTIONS:
        if [len(p) for p in partitions(frame, d)] != COUNTS[d]: raise ValueError("Source-only split membership differs")
    if environment()["packages"] != spec["environment_packages"]: raise ValueError("Cross-site environment changed")
    for name, digest in spec["source_sha256"].items():
        if file_hash(name) != digest: raise ValueError("Frozen cross-site source changed: "+name)
    weight_record(template["model"]["id"], spec["weights_manifest"])
    if require_preflight:
        pin = spec["preflight"]
        if not pin or file_hash(pin["path"]) != pin["sha256"]: raise ValueError("Cross-site preflight missing or changed")
        proof = json.loads(Path(pin["path"]).read_text())
        if not proof["all_passed"] or proof["source_sha256"] != spec["source_sha256"] or proof["environment"]["packages"] != spec["environment_packages"]:
            raise ValueError("Cross-site preflight source/runtime differs")
        if proof["split_audit"] != split_audit(frame): raise ValueError("Preflight source/target roles changed")
    return spec, template


def resolved_config(path, direction, require_preflight=True):
    spec, template = verify_spec(path, require_preflight)
    if direction not in DIRECTIONS: raise ValueError("Unregistered direction")
    config = {key: copy.deepcopy(template[key]) for key in ["seed", "data", "validation_fold", "model", "image", "training", "representation", "tracking"]}
    config.update(name=spec["name"]+"-"+direction, scope=SCOPE,
        reference="03-inspired-harmonized-dualview-source-only-screen",
        deviation="Dual-view DINOv3; frozen fold0 source-validation and target-evaluation subsets; one common training seed.",
        cross_site={"direction": direction, "source": DIRECTIONS[direction][0], "target": DIRECTIONS[direction][1],
            "initialization": spec["initialization"], "target_inference_after_selection_only": True})
    config["training"]["amp_init_scale"] = 65536.
    config["tracking"]["group"] = spec["name"]
    config["research"] = {"family": SCOPE, "policy_id": "server-harmonized-v2", "policy_sha256": spec["policy_sha256"],
        "study": spec["name"], "study_config": str(path), "study_sha256": file_hash(path),
        "source_sha256": spec["source_sha256"], "changed_factors": ["source_institution_training_population"],
        "architecture_reference_only": {"config": spec["template"], "sha256": spec["template_sha256"]},
        "source_prior_control": "median_of_source_training_ages_only"}
    return config


def advance_selection(best_score, best_epoch, bad_epochs, epoch, source_validation_mae):
    if not np.isfinite(source_validation_mae): raise ValueError("Nonfinite source validation score")
    improved = source_validation_mae < best_score-1e-4
    return ((float(source_validation_mae), int(epoch), 0, True) if improved else
        (best_score, best_epoch, bad_epochs+1, False))


def target_comparison(frame, prediction, median, draws=1000):
    """Paired whole-group bootstrap; macro bins fixed to those observed in target."""
    y = frame.age_years.to_numpy(float)
    error, dummy = np.abs(np.asarray(prediction)-y), np.abs(median-y)
    if error.shape != y.shape or not np.isfinite(error).all(): raise ValueError("Invalid target predictions")
    _, group = np.unique(frame.group_id.astype(str), return_inverse=True)
    n = np.bincount(group)
    sampled = np.random.default_rng(20260903).integers(0, len(n), (draws, len(n)))
    masks = [frame.age_bin.eq(b).to_numpy() for b in AGE_LABELS if frame.age_bin.eq(b).any()]
    counts = np.column_stack([np.bincount(group, weights=m, minlength=len(n)) for m in masks])
    denominators = counts[sampled].sum(axis=1)
    valid = (denominators > 0).all(axis=1)
    if valid.sum() < 950: raise ValueError("Too few group draws preserve all observed target bins")
    def distribution(values, macro):
        if not macro: return np.bincount(group, weights=values)[sampled].sum(axis=1)/n[sampled].sum(axis=1)
        sums = np.column_stack([np.bincount(group, weights=np.where(m, values, 0.), minlength=len(n)) for m in masks])
        return (sums[sampled].sum(axis=1)[valid]/denominators[valid]).mean(axis=1)
    rows = []
    for metric in ["macro_mae", "mae"]:
        macro = metric == "macro_mae"
        point = float(np.mean([np.mean((error-dummy)[m]) for m in masks])) if macro else float((error-dummy).mean())
        delta = distribution(error-dummy, macro)
        low, high = np.quantile(delta, [.025, .975])
        absolute = np.quantile(distribution(error, macro), [.025, .975])
        rows.append({"metric": metric, "difference_vs_source_median": point, "conditional_ci95_low": float(low),
            "conditional_ci95_high": float(high), "model_ci95_low": float(absolute[0]), "model_ci95_high": float(absolute[1]),
            "bootstrap_draws": draws, "valid_draws": len(delta), "resampled_groups": len(n), "observed_age_bins": len(masks),
            "role": "co_primary_direction" if macro else "secondary", "multiplicity_adjusted": False})
    return rows


def evaluation_report(train, source_val, target, source_predictions, target_predictions):
    median = float(train.age_years.median())
    metrics, subgroups = {}, []
    for role, frame, values in [("source_validation", source_val, source_predictions), ("target", target, target_predictions)]:
        values = np.asarray(values)
        if values.shape != (len(frame),): raise ValueError("Prediction membership mismatch")
        metrics[role] = {"model": named_metrics(frame.age_years, values),
            "source_median": named_metrics(frame.age_years, np.full(len(frame), median))}
        for age_bin in frame.age_bin.drop_duplicates():
            mask = frame.age_bin.to_numpy() == age_bin
            subgroups.append({"role": role, "age_bin": age_bin, "n": int(mask.sum()),
                "model_mae": float(np.abs(values[mask]-frame.loc[mask, "age_years"].to_numpy()).mean()),
                "model_bias": float((values[mask]-frame.loc[mask, "age_years"].to_numpy()).mean()),
                "source_median_mae": float(np.abs(median-frame.loc[mask, "age_years"].to_numpy()).mean())})
    common = set(train.age_bin)&set(source_val.age_bin)&set(target.age_bin)
    support = {"age_bins": [b for b in AGE_LABELS if b in common]}
    for role, frame, values in [("source_validation", source_val, source_predictions), ("target", target, target_predictions)]:
        mask = frame.age_bin.isin(common).to_numpy()
        support[role] = named_metrics(frame.loc[mask, "age_years"], np.asarray(values)[mask])
    metrics["common_bin_support"] = support
    return metrics, subgroups, target_comparison(target, target_predictions, median)
