"""Prove unchanged 08C computation, runtime, geometry and fold-0 cloud reuse."""
import argparse
import ast
import hashlib
import inspect
import json
import os
from pathlib import Path
import subprocess
import sys

os.environ["CUDA_VISIBLE_DEVICES"] = ""
for name in ["OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"]:
    os.environ[name] = "4"
sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"src"))
from dental_age import representation_training as old_training
from dental_age import representation_cv_training as new_training
from dental_age.data import load_development
from dental_age.fixed_ensemble import load_inputs as load_global_inputs
from dental_age.provenance import environment, file_hash, git_state, utc_now, write_json
from dental_age.representation_cv import (VARIANTS, cv_config, cv_jobs, scientific_recipe,
    validate_fold, verify_cv)
from dental_age.representation_study import SCOPE, validate_representation, variant_config
from dental_age.three_model_ensemble import checked_restore


def computation_parity():
    old = ast.parse(inspect.getsource(old_training.train_model))
    new = ast.parse(inspect.getsource(new_training.train_model))
    if ast.dump(old, include_attributes=False) != ast.dump(new, include_attributes=False):
        raise ValueError("08E training computation differs from the completed 08C trainer")
    bindings = []
    for name in old_training.train_model.__code__.co_names:
        if name in old_training.__dict__ and name != "SCOPE":
            if old_training.__dict__[name] is not new_training.__dict__.get(name):
                raise ValueError(f"Training global binding changed: {name}")
            bindings.append(name)
    return {"entire_train_model_ast_equal": True, "identical_global_bindings_except_scope": sorted(bindings)}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--spec", default="configs/representation-cv.yaml")
    parser.add_argument("--output", default="configs/representation-cv-reuse.json")
    args = parser.parse_args()
    output = Path(args.output)
    if git_state()["dirty"] or output.exists() or not output.resolve().is_relative_to(Path.cwd().resolve()):
        raise SystemExit("Audit committed sources to a new project-local output")
    spec, parent, global_spec = verify_cv(args.spec, require_reuse=False)
    parity = computation_parity()
    manifest, _, _ = load_development(spec["prepared_dir"])
    assert len(manifest) == 1727 and file_hash(Path(spec["prepared_dir"])/"development.csv") == spec["manifest_sha256"]
    assert set(manifest.cv_fold) == set(range(5)) and manifest.groupby("group_id").cv_fold.nunique().eq(1).all()
    assert len([j for j in cv_jobs(spec) if j[2] != 0]) == 8
    preflight = json.loads(Path(parent["preflight"]["path"]).read_text())
    assert preflight["all_passed"] and preflight["environment"]["packages"] == environment()["packages"]
    assert preflight["batch_size"] == spec["training"]["batch_size"] == 16
    assert preflight["seed"] == spec["seed"] == 20260903
    for path, digest in preflight["source_sha256"].items():
        assert file_hash(path) == digest
    old_manifest, bases, global_records = load_global_inputs(global_spec)
    assert old_manifest.sample_id.equals(manifest.sample_id)
    fold0, recipes = [], []
    for variant in VARIANTS:
        original = variant_config(spec["parent_representation"], variant)
        for fold in range(5):
            config = cv_config(args.spec, variant, fold, require_reuse=False)
            assert scientific_recipe(config) == scientific_recipe(original)
            assert config["validation_fold"] == fold
            if fold == 0:
                assert config == original
            recipes.append({"variant": variant, "fold": fold, "scientific_recipe_equal_to_08c": True,
                "training_n": int((manifest.cv_fold != fold).sum()), "validation_n": int((manifest.cv_fold == fold).sum())})
        pin = spec["fold0"][variant]
        old_record = validate_representation(pin["directory"], original, manifest)
        record, predictions = validate_fold(pin["directory"], original, manifest)
        assert old_record["metrics"] == record["metrics"]
        _, restore = checked_restore(pin["directory"], pin, SCOPE)
        assert record["run_id"] == old_record["run_id"] == pin["run_id"]
        part = next(p for p in preflight["variants"] if p["variant"] == variant)
        assert part["both_parameter_groups_changed"] and part["checkpoint_replay_bitwise_equal"]
        assert any(b["physical_batch"] == 16 and b["successful_updates"] > 0 for b in part["batch_checks"])
        provenance = json.loads((Path(pin["directory"])/"provenance.json").read_text())
        assert provenance["model_parameters"] == part["parameters"]
        for path, digest in provenance["source_sha256"].items():
            historical = subprocess.check_output(["git", "show", f"{provenance['git']['commit']}:{path}"])
            assert hashlib.sha256(historical).hexdigest() == digest == file_hash(path)
        fold0.append({"variant": variant, "run_id": pin["run_id"], "restored_payloads": restore["restored_payloads"],
            "metrics": record["metrics"], "unchanged_config_and_predictions": True,
            "preflight_batch16_peak_allocated_bytes": next(b["peak_allocated_bytes"] for b in part["batch_checks"] if b["physical_batch"] == 16)})
    report = {"created_at": utc_now(), "git": git_state(), "all_passed": True, "environment": environment(),
        "source_sha256": spec["source_sha256"], "parent_representation_sha256": spec["parent_representation_sha256"],
        "manifest_sha256": spec["manifest_sha256"], "development_images": len(manifest),
        "seed": spec["seed"], "new_training_jobs": 8, "computation": parity, "resolved_recipes": recipes,
        "reused_fold0": fold0, "global_oof_payloads": sum(r["restored_payloads"] for r in global_records.values()),
        "preflight_reused_without_scientific_change": True, "holdout_evaluated": False, "new_training_performed": False}
    write_json(output, report)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
