"""One registered CORAL package against the completed style source-only control."""
import copy
import json
from pathlib import Path

from .coral import SCOPE, UDA
from .cross_site import SCOPE as SOURCE_SCOPE
from .data import load_config
from .iium_lr_repair import SCIENTIFIC, paired_comparison as original_pairs, scientific_changes as original_changes
from .provenance import file_hash
from .style_screen import verify_spec as verify_parent
from .three_model_ensemble import checked_restore

SPEC="configs/coral-screen.yaml"
FAMILY="stage04-coral-uda"
PREFLIGHT="cross-site-coral-preflight"
SUMMARY="cross-site-coral-summary"


def require_coral_change(control,candidate):
    if any(candidate[k]!=control[k] for k in SCIENTIFIC) or candidate.get("uda")!=UDA or "uda" in control:
        raise ValueError("Only the frozen unlabeled CORAL package may change from style")
    if candidate.get("scope")!=SCOPE: raise ValueError("UDA must not be labeled source-only")


def scientific_changes(control,candidate):
    changes=original_changes(control,candidate)
    if control.get("uda")!=candidate.get("uda"):
        changes["uda"]={"control":control.get("uda"),"candidate":candidate.get("uda")}
    return changes


def verify_spec(path=SPEC,require_preflight=True):
    spec=load_config(path)
    expected={"name":"stage04-coral-v1","output":"runs/stage04-coral-v1","seed":20260903,
        "direction":"iium_to_fkg","new_training_jobs":1,"backbone_lr":3e-6,"head_lr":2e-4,
        "changed_factors":["unlabeled_target_covariance_alignment"],"uda":UDA,"epochs":20,"patience":5,
        "selection":"source_validation_mae","batch_size":16,"cpu_threads":4,"num_workers":2,
        "gpu_memory_fraction":.2,"minimum_free_gpu_mib":12288,"preflight_batches":[2,16],
        "primary_population":"target","primary_metric":"macro_mae","primary_reference":"style",
        "holdout_evaluated":False,"additional_training_seeds":False,"automatic_full_cv":False,
        "target_used_for_selection":False,"target_adaptation_images_used_for_training":True,
        "target_labels_used_for_training":False,"target_evaluation_used_for_training":False}
    if any(spec[k]!=v for k,v in expected.items()): raise ValueError("Unregistered CORAL protocol")
    verify_parent(spec["parent_config"])
    for key in ["parent_config","parent_verification","historical_reference","raw_verification"]:
        if file_hash(spec[key])!=spec[key+"_sha256"]: raise ValueError("Changed frozen CORAL input: "+key)
    proof=json.loads(Path(spec["parent_verification"]).read_text())
    if not proof["all_passed"] or proof["model_run_id"]!=spec["control"]["run_id"]: raise ValueError("Unverified style control")
    for name in ["control","raw_reference"]:
        checked_restore(spec[name]["directory"],spec[name],SOURCE_SCOPE)
    if not json.loads(Path(spec["raw_verification"]).read_text())["all_passed"]: raise ValueError("Unverified raw reference")
    control=json.loads((Path(spec["control"]["directory"])/"config.json").read_text())
    if any(file_hash(name)!=sha for name,sha in spec["source_sha256"].items()): raise ValueError("Frozen CORAL source changed")
    if not Path(spec["output"]).resolve().is_relative_to(Path("runs").resolve()): raise ValueError("Output outside project runs")
    if require_preflight:
        pin=spec["preflight"]
        if file_hash(pin["path"])!=pin["sha256"]: raise ValueError("CORAL preflight changed")
        checked_restore(pin["directory"],pin,PREFLIGHT)
        pre=json.loads(Path(pin["path"]).read_text())
        if (not pre["all_passed"] or pre["source_sha256"]!=spec["source_sha256"]
            or pre["seed"]!=20260903 or [c["batch_size"] for c in pre["checks"]]!=[2,16]
            or not all(c["zero_weight_bitwise_parity"] and c["nonzero_coral_updates_backbone"]
                       and c["serialized_replay_bitwise_equal"] for c in pre["checks"])):
            raise ValueError("Preflight does not validate this CORAL/control recipe")
    return spec,proof,control


def resolved_config(path=SPEC,require_preflight=True):
    spec,_,control=verify_spec(path,require_preflight)
    config=copy.deepcopy(control)
    config.update(name=spec["name"],scope=SCOPE,reference=FAMILY,uda=copy.deepcopy(UDA),
        deviation="Harmonized dual-view ConvNeXt CORAL+style, fixed unlabeled target folds1-4/batch8; source-selected development evaluation.")
    config["tracking"]["group"]=spec["name"]
    config["research"].update(family=FAMILY,study=spec["name"],study_config=str(path),study_sha256=file_hash(path),
        changed_factors=spec["changed_factors"],control=spec["control"],raw_reference=spec["raw_reference"],
        source_sha256={**control["research"]["source_sha256"],**spec["source_sha256"]},
        parent_verification_sha256=spec["parent_verification_sha256"])
    require_coral_change(control,config)
    return config


def paired_comparison(frame,candidate,control,role,reference="style"):
    if reference not in {"style","raw"}: raise ValueError("Unknown CORAL reference")
    rows=original_pairs(frame,candidate,control,role)
    for row in rows:
        row["reference"]=reference
        row["role"]="primary" if reference=="style" and role=="target" and row["metric"]=="macro_mae" else "secondary"
    return rows
