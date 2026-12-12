"""One registered IIUM intervention; reuse the immutable source-only trainer."""
import copy
import json
from pathlib import Path

import numpy as np

from .cross_site import SCOPE, verify_spec as verify_parent
from .data import load_config
from .provenance import file_hash
from .three_model_ensemble import checked_restore

SPEC = "configs/iium-lr-repair.yaml"
FAMILY = "iium-source-lower-backbone-lr"
PREFLIGHT = "iium-source-lower-lr-preflight"
SUMMARY = "iium-source-lower-lr-summary"
SCIENTIFIC = ["seed", "data", "validation_fold", "model", "image", "training", "representation", "cross_site"]


def scientific_changes(control, candidate):
    def leaves(value, prefix=""):
        if not isinstance(value, dict):
            return {prefix: value}
        result = {}
        for key, child in value.items():
            result.update(leaves(child, prefix+"."+key if prefix else key))
        return result
    a = leaves({k: control[k] for k in SCIENTIFIC})
    b = leaves({k: candidate[k] for k in SCIENTIFIC})
    return {key: {"control": a.get(key), "candidate": b.get(key)} for key in sorted(a.keys()|b.keys()) if a.get(key) != b.get(key)}


def require_single_change(control, candidate):
    expected = {"training.backbone_learning_rate": {"control": 3e-5, "candidate": 3e-6}}
    if scientific_changes(control, candidate) != expected:
        raise ValueError("Only the registered backbone LR change is permitted")


def verify_spec(path=SPEC, require_preflight=True):
    spec = load_config(path)
    expected = {"name": "iium-lr-repair-v1", "output": "runs/iium-lr-repair-v1", "seed": 20260903,
        "direction": "iium_to_fkg", "new_training_jobs": 1, "backbone_lr": 3e-6, "control_backbone_lr": 3e-5,
        "head_lr": 2e-4, "changed_factors": ["training.backbone_learning_rate"], "epochs": 20, "patience": 5,
        "selection": "source_validation_mae", "batch_size": 16, "cpu_threads": 4, "num_workers": 2,
        "gpu_memory_fraction": .2, "minimum_free_gpu_mib": 12288, "preflight_batches": [2, 16],
        "source_recovery_minimum_prediction_std": 1., "source_recovery_minimum_gain_vs_median": .5,
        "holdout_evaluated": False, "additional_training_seeds": False, "automatic_full_cv": False,
        "target_used_for_selection": False}
    if any(spec[k] != value for k,value in expected.items()):
        raise ValueError("Unregistered IIUM repair protocol")
    parent, _ = verify_parent(spec["parent_config"])
    for key in ["parent_config", "parent_verification", "audit_verification"]:
        if file_hash(spec[key]) != spec[key+"_sha256"]:
            raise ValueError("Frozen repair input changed: "+key)
    for key in ["parent_verification", "audit_verification"]:
        if not json.loads(Path(spec[key]).read_text())["all_passed"]:
            raise ValueError("Unverified repair parent")
    checked_restore(spec["control"]["directory"], spec["control"], SCOPE)
    control = json.loads((Path(spec["control"]["directory"])/"config.json").read_text())
    if control["cross_site"]["direction"] != spec["direction"] or control["seed"] != spec["seed"]:
        raise ValueError("Incorrect source-only control")
    if any(file_hash(name) != digest for name,digest in spec["source_sha256"].items()):
        raise ValueError("Frozen repair source changed")
    if not Path(spec["output"]).resolve().is_relative_to(Path("runs").resolve()):
        raise ValueError("Repair output must stay inside project runs")
    if require_preflight:
        pin = spec["preflight"]
        if file_hash(pin["path"]) != pin["sha256"]:
            raise ValueError("Repair preflight changed")
        checked_restore(pin["directory"], pin, PREFLIGHT)
        proof = json.loads(Path(pin["path"]).read_text())
        if (not proof["all_passed"] or proof["seed"] != spec["seed"]
                or proof["source_sha256"] != spec["source_sha256"]
                or [r["batch_size"] for r in proof["checks"]] != spec["preflight_batches"]
                or proof["scientific_changes"] != {"training.backbone_learning_rate": {"control": 3e-5, "candidate": 3e-6}}):
            raise ValueError("Repair preflight does not cover this intervention")
    return spec, parent, control


def resolved_config(path=SPEC, require_preflight=True):
    spec, parent, control = verify_spec(path, require_preflight)
    config = copy.deepcopy(control)
    config["training"]["backbone_learning_rate"] = spec["backbone_lr"]
    config.update(name=spec["name"], scope=SCOPE, reference=FAMILY,
        deviation="Single IIUM-only intervention: backbone LR 3e-5 to 3e-6; original pretrained restart.")
    config["tracking"]["group"] = spec["name"]
    config["research"] = {"family": FAMILY, "policy_id": control["research"]["policy_id"],
        "policy_sha256": parent["policy_sha256"], "study": spec["name"], "study_config": str(path),
        "study_sha256": file_hash(path), "source_sha256": {**parent["source_sha256"], **spec["source_sha256"]},
        "changed_factors": spec["changed_factors"], "control": spec["control"],
        "audit_verification_sha256": spec["audit_verification_sha256"], "initialization": "original_external_pretrained_weights"}
    require_single_change(control, config)
    return config


def recovery(spec, metrics):
    model, median = metrics["model"], metrics["source_median"]
    gain = median["mae"]-model["mae"]
    spread = model["prediction_std"] >= spec["source_recovery_minimum_prediction_std"]
    accuracy = gain >= spec["source_recovery_minimum_gain_vs_median"]
    return {"source_only": True, "gain_vs_source_training_median": gain,
        "prediction_std_guard_passed": bool(spread), "mae_gain_guard_passed": bool(accuracy),
        "recovered_by_registered_source_criteria": bool(spread and accuracy),
        "used_for_checkpoint_selection": False, "automatic_promotion": False}


def paired_comparison(frame, candidate, control, role):
    """Whole-group paired bootstrap; source MAE primary, remaining comparisons secondary."""
    y = frame.age_years.to_numpy(float)
    difference = np.abs(np.asarray(candidate)-y)-np.abs(np.asarray(control)-y)
    if difference.shape != y.shape or not np.isfinite(difference).all():
        raise ValueError("Invalid paired predictions")
    _, group = np.unique(frame.group_id.astype(str), return_inverse=True)
    n = np.bincount(group)
    sampled = np.random.default_rng(20260903).integers(0, len(n), (1000, len(n)))
    sums = np.bincount(group, weights=difference)
    draws = sums[sampled].sum(axis=1)/n[sampled].sum(axis=1)
    masks = [frame.age_bin.eq(label).to_numpy() for label in sorted(frame.age_bin.unique())]
    counts = np.column_stack([np.bincount(group, weights=mask, minlength=len(n)) for mask in masks])
    bin_sums = np.column_stack([np.bincount(group, weights=np.where(mask, difference, 0.), minlength=len(n)) for mask in masks])
    denominators = counts[sampled].sum(axis=1)
    valid = (denominators > 0).all(axis=1)
    if valid.sum() < 950:
        raise ValueError("Insufficient complete-bin bootstrap draws")
    macro = (bin_sums[sampled].sum(axis=1)[valid]/denominators[valid]).mean(axis=1)
    result = []
    for metric, point, values in [("mae", difference.mean(), draws),
            ("macro_mae", np.mean([difference[m].mean() for m in masks]), macro)]:
        low, high = np.quantile(values, [.025, .975])
        result.append({"population": role, "metric": metric, "candidate_minus_control": float(point),
            "conditional_ci95_low": float(low), "conditional_ci95_high": float(high), "bootstrap_draws": 1000,
            "valid_draws": len(values), "resampled_groups": len(n),
            "role": "primary" if role == "source_validation" and metric == "mae" else "secondary",
            "multiplicity_adjusted": False})
    return result
