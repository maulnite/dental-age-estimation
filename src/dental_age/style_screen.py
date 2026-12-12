"""One photometric intervention against the verified viable IIUM source-only control."""
import copy
import json
from pathlib import Path

from .cross_site import SCOPE
from .data import load_config
from .iium_lr_repair import (paired_comparison as original_pairs, recovery, scientific_changes,
                             verify_spec as verify_parent, SCIENTIFIC)
from .provenance import file_hash
from .style_augmentation import STYLE
from .three_model_ensemble import checked_restore

SPEC = "configs/style-screen.yaml"
PREFLIGHT = "source-only-style-preflight"
SUMMARY = "source-only-style-screen-summary"
FAMILY = "stage04-source-only-photometric-style"


def require_style_change(control, candidate):
    expected = copy.deepcopy(control)
    expected["image"].update(augmentation="photometric_style_v1", style=STYLE)
    if any(candidate[key] != expected[key] for key in SCIENTIFIC):
        raise ValueError("Only the registered photometric style package may change")


def verify_spec(path=SPEC, require_preflight=True):
    spec = load_config(path)
    expected = {"name": "stage04-style-v1", "output": "runs/stage04-style-v1", "seed": 20260903,
        "direction": "iium_to_fkg", "new_training_jobs": 1, "backbone_lr": 3e-6, "head_lr": 2e-4,
        "changed_factors": ["training_photometric_augmentation"], "style": STYLE,
        "epochs": 20, "patience": 5, "selection": "source_validation_mae", "batch_size": 16,
        "cpu_threads": 4, "num_workers": 2, "gpu_memory_fraction": .2, "minimum_free_gpu_mib": 12288,
        "preflight_batches": [2,16], "primary_population": "target", "primary_metric": "macro_mae",
        "source_recovery_minimum_prediction_std": 1., "source_recovery_minimum_gain_vs_median": .5,
        "holdout_evaluated": False, "additional_training_seeds": False, "automatic_full_cv": False,
        "target_used_for_selection": False, "target_used_for_training": False}
    if any(spec[key] != value for key,value in expected.items()):
        raise ValueError("Unregistered style-screen protocol")
    verify_parent(spec["parent_config"])
    for key in ["parent_config", "parent_verification", "historical_reference"]:
        if file_hash(spec[key]) != spec[key+"_sha256"]:
            raise ValueError("Frozen style input changed: "+key)
    parent_proof = json.loads(Path(spec["parent_verification"]).read_text())
    if not parent_proof["all_passed"] or parent_proof["model_run_id"] != spec["control"]["run_id"]:
        raise ValueError("Style control was not independently verified")
    checked_restore(spec["control"]["directory"], spec["control"], SCOPE)
    control = json.loads((Path(spec["control"]["directory"])/"config.json").read_text())
    if control["training"]["backbone_learning_rate"] != 3e-6 or control["image"]["augmentation"] != "baseline":
        raise ValueError("Wrong style control recipe")
    if any(file_hash(name) != digest for name,digest in spec["source_sha256"].items()):
        raise ValueError("Frozen style source changed")
    if not Path(spec["output"]).resolve().is_relative_to(Path("runs").resolve()):
        raise ValueError("Keep style outputs inside project runs")
    if require_preflight:
        pin = spec["preflight"]
        if file_hash(pin["path"]) != pin["sha256"]:
            raise ValueError("Missing or changed style preflight")
        checked_restore(pin["directory"], pin, PREFLIGHT)
        proof = json.loads(Path(pin["path"]).read_text())
        if (not proof["all_passed"] or proof["source_sha256"] != spec["source_sha256"]
                or [row["batch_size"] for row in proof["checks"]] != [2,16]
                or not proof["augmentation_audit"]["all_passed"]):
            raise ValueError("Style preflight does not cover this recipe")
    return spec, parent_proof, control


def resolved_config(path=SPEC, require_preflight=True):
    spec, _, control = verify_spec(path, require_preflight)
    config = copy.deepcopy(control)
    config["image"].update(augmentation="photometric_style_v1", style=copy.deepcopy(STYLE))
    config.update(name=spec["name"], reference=FAMILY,
        deviation="Photometric-only style augmentation; frozen baseline geometry, autocontrast, and RNG preserved.")
    config["tracking"]["group"] = spec["name"]
    config["research"].update(family=FAMILY, study=spec["name"], study_config=str(path),
        study_sha256=file_hash(path), changed_factors=spec["changed_factors"], control=spec["control"],
        source_sha256={**control["research"]["source_sha256"], **spec["source_sha256"]},
        parent_verification_sha256=spec["parent_verification_sha256"])
    require_style_change(control, config)
    return config


def paired_comparison(frame, candidate, control, role):
    rows = original_pairs(frame, candidate, control, role)
    for row in rows:
        row["role"] = "primary" if role == "target" and row["metric"] == "macro_mae" else "secondary"
    return rows
