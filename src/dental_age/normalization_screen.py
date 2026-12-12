"""One intensity intervention against the verified viable IIUM source-only control."""
import copy
import json
from pathlib import Path

from .cross_site import SCOPE
from .data import load_config
from .iium_lr_repair import (paired_comparison as original_pairs, recovery, scientific_changes,
                             verify_spec as verify_parent, SCIENTIFIC)
from .provenance import file_hash
from .intensity_normalization import INTENSITY, runtime
from .style_screen import verify_spec as verify_style
from .three_model_ensemble import checked_restore

SPEC = "configs/normalization-screen.yaml"
PREFLIGHT = "source-only-normalization-preflight"
SUMMARY = "source-only-normalization-screen-summary"
FAMILY = "stage04-source-only-intensity-normalization"


def require_normalization_change(control, candidate):
    expected = copy.deepcopy(control)
    expected["image"].update(preprocessing="percentile_clahe_v1", intensity=INTENSITY)
    if any(candidate[key] != expected[key] for key in SCIENTIFIC):
        raise ValueError("Only the registered per-image intensity package may change")


def verify_spec(path=SPEC, require_preflight=True):
    spec = load_config(path)
    expected = {"name": "stage04-normalization-v1", "output": "runs/stage04-normalization-v1", "seed": 20260903,
        "direction": "iium_to_fkg", "new_training_jobs": 1, "backbone_lr": 3e-6, "head_lr": 2e-4,
        "changed_factors": ["per_image_intensity_preprocessing"], "intensity": INTENSITY,
        "epochs": 20, "patience": 5, "selection": "source_validation_mae", "batch_size": 16,
        "cpu_threads": 4, "num_workers": 2, "gpu_memory_fraction": .2, "minimum_free_gpu_mib": 12288,
        "preflight_batches": [2,16], "primary_population": "target", "primary_metric": "macro_mae",
        "source_recovery_minimum_prediction_std": 1., "source_recovery_minimum_gain_vs_median": .5,
        "holdout_evaluated": False, "additional_training_seeds": False, "automatic_full_cv": False,
        "target_used_for_selection": False, "target_used_for_training": False, "style_combined": False,
        "secondary_style_comparisons": True}
    if any(spec[key] != value for key,value in expected.items()):
        raise ValueError("Unregistered normalization-screen protocol")
    verify_parent(spec["parent_config"])
    for key in ["parent_config", "parent_verification", "historical_reference", "style_config", "style_verification", "dependency_spec"]:
        if file_hash(spec[key]) != spec[key+"_sha256"]:
            raise ValueError("Frozen normalization input changed: "+key)
    parent_proof = json.loads(Path(spec["parent_verification"]).read_text())
    if not parent_proof["all_passed"] or parent_proof["model_run_id"] != spec["control"]["run_id"]:
        raise ValueError("Normalization control was not independently verified")
    verify_style(spec["style_config"])
    style_proof = json.loads(Path(spec["style_verification"]).read_text())
    if not style_proof["all_passed"] or style_proof["model_run_id"] != spec["style_reference"]["run_id"]:
        raise ValueError("Unverified style reference")
    checked_restore(spec["style_reference"]["directory"], spec["style_reference"], SCOPE)
    current_runtime = runtime()
    if current_runtime != spec["preprocessing_runtime"] or current_runtime["opencv_python_headless"] != "4.8.1.78":
        raise ValueError("Normalization runtime changed")
    checked_restore(spec["control"]["directory"], spec["control"], SCOPE)
    control = json.loads((Path(spec["control"]["directory"])/"config.json").read_text())
    if control["training"]["backbone_learning_rate"] != 3e-6 or control["image"]["augmentation"] != "baseline":
        raise ValueError("Wrong normalization control recipe")
    if any(file_hash(name) != digest for name,digest in spec["source_sha256"].items()):
        raise ValueError("Frozen normalization source changed")
    if not Path(spec["output"]).resolve().is_relative_to(Path("runs").resolve()):
        raise ValueError("Keep normalization outputs inside project runs")
    if require_preflight:
        pin = spec["preflight"]
        if file_hash(pin["path"]) != pin["sha256"]:
            raise ValueError("Missing or changed normalization preflight")
        checked_restore(pin["directory"], pin, PREFLIGHT)
        proof = json.loads(Path(pin["path"]).read_text())
        if (not proof["all_passed"] or proof["source_sha256"] != spec["source_sha256"]
                or [row["batch_size"] for row in proof["checks"]] != [2,16]
                or not proof["preprocessing_audit"]["all_passed"]
                or proof["preprocessing_audit"]["runtime"] != spec["preprocessing_runtime"]
                or not proof["preprocessing_audit"]["raw_crop_coordinates_preserved"]
                or not proof["preprocessing_audit"]["notebook_pixel_parity"]):
            raise ValueError("Normalization preflight does not cover this recipe")
    return spec, parent_proof, control


def resolved_config(path=SPEC, require_preflight=True):
    spec, _, control = verify_spec(path, require_preflight)
    config = copy.deepcopy(control)
    config["image"].update(preprocessing="percentile_clahe_v1", intensity=copy.deepcopy(INTENSITY))
    config.update(name=spec["name"], reference=FAMILY,
        deviation="Per-original-image percentile/CLAHE preprocessing; raw crop, baseline augmentation and RNG preserved.")
    config["tracking"]["group"] = spec["name"]
    config["research"].update(family=FAMILY, study=spec["name"], study_config=str(path),
        study_sha256=file_hash(path), changed_factors=spec["changed_factors"], control=spec["control"],
        source_sha256={**control["research"]["source_sha256"], **spec["source_sha256"]},
        parent_verification_sha256=spec["parent_verification_sha256"], preprocessing_runtime=spec["preprocessing_runtime"],
        style_reference=spec["style_reference"])
    require_normalization_change(control, config)
    return config


def paired_comparison(frame, candidate, control, role, reference="raw"):
    if reference not in {"raw","style"}: raise ValueError("Unknown normalization comparison reference")
    rows = original_pairs(frame, candidate, control, role)
    for row in rows:
        row["role"] = "primary" if reference == "raw" and role == "target" and row["metric"] == "macro_mae" else "secondary"
        row["reference"] = reference
    return rows
