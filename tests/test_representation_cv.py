"""08E guards, unchanged training computation, fixed inference and OOF lineage."""
import ast
import copy
import inspect
import json
from pathlib import Path
import importlib.util
import os
from unittest.mock import patch

import numpy as np
import pandas as pd
import pytest

from dental_age import representation_cv as cv
from dental_age import representation_training as old
from dental_age import representation_cv_training as new
from dental_age.cross_validation import combine_predictions, validate_predictions
from dental_age.data import load_config
from dental_age.metrics import age_bins


def test_full_training_function_and_global_bindings_are_unchanged():
    assert ast.dump(ast.parse(inspect.getsource(old.train_model))) == ast.dump(ast.parse(inspect.getsource(new.train_model)))
    for name in old.train_model.__code__.co_names:
        if name in old.__dict__ and name != "SCOPE":
            assert old.__dict__[name] is new.__dict__[name]
    assert old.SCOPE != new.SCOPE


def test_queue_has_exactly_eight_new_jobs_and_two_fold0_reuses():
    spec = load_config("configs/representation-cv.yaml")
    jobs = cv.cv_jobs(spec)
    assert len(jobs) == len(set(j[0] for j in jobs)) == 10
    assert [j[2] for j in jobs] == [0, 0, 1, 1, 2, 2, 3, 3, 4, 4]
    assert sum(fold > 0 for _, _, fold in jobs) == 8


def test_resolved_fold0_config_is_immutable_and_new_folds_only_change_metadata(monkeypatch):
    spec = load_config("configs/representation-cv.yaml")
    monkeypatch.setattr(cv, "verify_cv", lambda *a, **k: (spec, None, None))
    for variant in cv.VARIANTS:
        original = cv.variant_config(spec["parent_representation"], variant)
        assert cv.cv_config("configs/representation-cv.yaml", variant, 0) == original
        for fold in range(1, 5):
            config = cv.cv_config("configs/representation-cv.yaml", variant, fold)
            assert cv.scientific_recipe(config) == cv.scientific_recipe(original)
            assert config["validation_fold"] == fold
            assert config["seed"] == 20260903
            assert config["research"]["control"] == spec["fold0"][variant]
    with pytest.raises(ValueError):
        cv.cv_config("configs/representation-cv.yaml", "stretch_256", 1)
    with pytest.raises(ValueError):
        cv.cv_config("configs/representation-cv.yaml", cv.LETTER, 5)


def test_fixed_fusion_has_no_target_or_site_input_and_preserves_historical_rule():
    a = np.array([5., 25., 45., 70.])
    b, letter, dual = a+2, a-1, a+4
    predictions, weights = cv.fixed_predictions(a, b, letter, dual)
    global_prediction = (a+b)/2
    expected_w = 1/(1+np.exp(-np.clip(((global_prediction+dual)/2-45)/2, -30, 30)))
    assert list(predictions) == cv.METHODS
    np.testing.assert_array_equal(weights, expected_w)
    np.testing.assert_array_equal(predictions[cv.GLOBAL], global_prediction)
    np.testing.assert_array_equal(predictions[cv.SD_BLEND], (a+dual)/2)
    np.testing.assert_array_equal(predictions[cv.GD_BLEND], (global_prediction+dual)/2)
    np.testing.assert_array_equal(predictions[cv.GATE], (1-weights)*global_prediction+weights*dual)
    assert list(inspect.signature(cv.fixed_predictions).parameters) == ["stretch", "imagenet", "letter", "dual"]
    assert ((weights >= 0) & (weights <= 1)).all()


@pytest.mark.parametrize("bad", [[], [[1., 2.]], [np.nan, 1.], [np.inf, 1.], [1., 2., 3.]])
def test_fixed_fusion_rejects_misaligned_nonfinite_or_empty_vectors(bad):
    with pytest.raises(ValueError):
        cv.fixed_predictions([1., 2.], [1., 2.], [1., 2.], bad)


def synthetic():
    y = np.tile([6., 14., 24., 36., 50., 65.], 10)
    return pd.DataFrame({"sample_id": [f"synthetic_{i}" for i in range(60)], "age_years": y,
        "source": ["fkg_ub", "iium"]*30, "age_bin": np.asarray(age_bins(y).astype(object)),
        "group_id": [f"group_{i//2}" for i in range(60)], "cv_fold": [(i//2)%5 for i in range(60)]})


def test_oof_writer_reconstructs_manifest_order_and_five_model_lineages(tmp_path, monkeypatch):
    manifest = synthetic()
    parts, records = [], []
    for fold in range(5):
        frame = manifest.loc[manifest.cv_fold == fold].copy()
        frame["prediction"] = frame.age_years+fold*.1
        frame = validate_predictions(frame.sample(frac=1, random_state=fold), fold, manifest)
        frame["run_id"] = f"run_{fold}"
        parts.append(frame)
        records.append({"fold": fold, "run_id": f"run_{fold}", "artifact": f"artifact_{fold}",
            "best_epoch": 2, "completed_epochs": 3, "optimizer_updates": 6, "amp_skips": 0,
            "measured_epoch_seconds": 1., "metrics": cv.named_metrics(frame.age_years, frame.prediction)})
    monkeypatch.setattr(cv, "verify_cv", lambda *a, **k: ({"output": str(tmp_path), "name": "synthetic"}, None, None))
    captured = {}
    def publish(path, directory, names, name, scope, inputs, summary):
        captured.update(names=names, scope=scope, inputs=inputs)
        return {"status": "synthetic"}
    monkeypatch.setattr(cv, "publish", publish)
    cv.model_oof("synthetic", cv.LETTER, records, parts, manifest)
    saved = pd.read_csv(tmp_path/"aggregates"/cv.LETTER/"oof_predictions.csv")
    assert saved.sample_id.tolist() == manifest.sample_id.tolist()
    assert saved.run_id.tolist() == [f"run_{f}" for f in manifest.cv_fold]
    assert captured["scope"] == cv.OOF_SCOPE and len(captured["inputs"]) == 5
    assert len(captured["names"]) == 5
    with pytest.raises(ValueError):
        combine_predictions(parts[:-1], manifest)


def test_analysis_produces_only_predeclared_methods_folds_and_primary_comparison():
    frame = synthetic()
    a = frame.age_years.to_numpy()+np.sin(np.arange(len(frame)))
    predictions, _ = cv.fixed_predictions(a, a+.3, a-.2, a+.1)
    result = cv.analyze(frame, predictions)
    assert len(result["folds"]) == 35 and len(result["subgroups"]) == 56
    assert [(r["candidate"], r["reference"]) for r in result["comparisons"]] == cv.COMPARISONS
    assert sum(r["role"] == "primary" for r in result["comparisons"]) == 1
    assert all(not r["multiplicity_adjusted"] for r in result["comparisons"])


def test_policy_rejects_additional_training_seed_or_fusion_fit(monkeypatch):
    original = load_config("configs/representation-cv.yaml")
    for field, value in [("seed", 7), ("fit_fusion_parameters", True), ("new_training_jobs", 10)]:
        changed = copy.deepcopy(original)
        changed[field] = value
        monkeypatch.setattr(cv, "load_config", lambda _: changed)
        with pytest.raises(ValueError, match="frozen matched"):
            cv.verify_cv("synthetic", require_reuse=False)


def test_final_aggregate_writer_covers_synthetic_oof(tmp_path, monkeypatch):
    # Exercise the complete export path before the real eight-job queue starts.
    frame = synthetic()
    a = frame.age_years.to_numpy()+np.sin(np.arange(len(frame)))
    spec = {"output": str(tmp_path), "name": "synthetic"}
    records = {m: {"artifact": f"artifact_{m}"} for m in ["convnext_tiny_dinov3", "convnext_tiny_imagenet"]}
    monkeypatch.setattr(cv, "verify_cv", lambda *a, **k: (spec, None, {}))
    monkeypatch.setattr(cv, "load_global_inputs", lambda _: (frame, {"convnext_tiny_dinov3": a, "convnext_tiny_imagenet": a+.2}, records))
    monkeypatch.setattr(cv, "checked_restore", lambda *a, **k: None)
    new_records = {}
    for variant, delta in [(cv.LETTER, -.2), (cv.DUAL, .1)]:
        directory = tmp_path/variant
        directory.mkdir()
        saved = frame.copy()
        saved["prediction"] = a+delta
        saved.to_csv(directory/"oof_predictions.csv", index=False)
        (directory/"checksums.json").write_text("{}")
        new_records[variant] = {"directory": str(directory), "artifact": f"artifact_{variant}"}
    monkeypatch.setattr(cv, "publish", lambda *a, **k: {"scope": cv.SUMMARY_SCOPE})
    assert cv.study_summary("synthetic", new_records)["scope"] == cv.SUMMARY_SCOPE
    saved = pd.read_csv(tmp_path/"aggregate"/"oof_predictions.csv")
    assert saved.sample_id.tolist() == frame.sample_id.tolist()
    expected, weights = cv.fixed_predictions(a, a+.2, a-.2, a+.1)
    for name, values in expected.items():
        np.testing.assert_allclose(saved[f"prediction_{name}"], values, atol=1e-12, rtol=0)
    np.testing.assert_allclose(saved.historical_sigmoid_dual_weight, weights, atol=1e-12, rtol=0)
    assert len(pd.read_csv(tmp_path/"aggregate"/"paired-bootstrap.csv")) == 9


def test_independent_final_verifier_accepts_complete_synthetic_export(tmp_path, monkeypatch):
    # Validate the unattended post-training path without fitting a model or using W&B.
    monkeypatch.syspath_prepend(str(Path("scripts").resolve()))
    module_spec = importlib.util.spec_from_file_location("verify_representation_cv_test", "scripts/verify_representation_cv.py")
    verifier = importlib.util.module_from_spec(module_spec)
    with patch.dict(os.environ):
        module_spec.loader.exec_module(verifier)
    frame = synthetic()
    y = frame.age_years.to_numpy()
    a = y+np.sin(np.arange(len(y)))
    spec_path = tmp_path/"spec.yaml"
    spec_path.write_text("synthetic")
    spec = {"name": "synthetic", "output": str(tmp_path/"runs"), "folds": list(range(5)),
        "variants": cv.VARIANTS, "fold0": {}, "manifest_sha256": "synthetic", "source_sha256": {}, "seed": 20260903}
    root = Path(spec["output"])
    root.mkdir()
    global_records = {name: {"run_id": name, "artifact": name, "restored_payloads": 8} for name in ["convnext_tiny_dinov3", "convnext_tiny_imagenet"]}
    global_inputs = (frame, {"convnext_tiny_dinov3": a, "convnext_tiny_imagenet": a+.2}, global_records)
    monkeypatch.setattr(cv, "verify_cv", lambda *args, **kw: (spec, None, {}))
    monkeypatch.setattr(cv, "load_global_inputs", lambda _: global_inputs)
    monkeypatch.setattr(cv, "checked_restore", lambda *args, **kw: None)
    bundles, folds = {}, {}
    def publish(path, directory, names, name, scope, inputs, summary):
        result = {"run_id": name, "artifact": name, "scope": scope, "wandb_url": "synthetic"}
        (directory/"checksums.json").write_text("{}")
        (directory/"provenance.json").write_text(json.dumps({"git": {"commit": "synthetic"},
            "spec_sha256": cv.file_hash(spec_path), "manifest_sha256": "synthetic"}))
        bundles[str(directory)] = (result, {"run_id": name, "restored_payloads": len(names)+2})
        return result
    monkeypatch.setattr(cv, "publish", publish)
    state = {"status": "independent-verification", "jobs": {}}
    oofs = {}
    for variant, offset in [(cv.LETTER, -.2), (cv.DUAL, .1)]:
        parts, records = [], []
        for fold in range(5):
            directory = root/f"{variant}-f{fold}"
            directory.mkdir()
            (directory/"config.json").write_text(json.dumps({"scope": "synthetic"}))
            (directory/"optimizer-specification.json").write_text("[]")
            if fold == 0:
                spec["fold0"][variant] = {"directory": str(directory)}
            part = frame.loc[frame.cv_fold == fold].copy()
            part["prediction"] = a[frame.cv_fold.to_numpy() == fold]+offset
            part = validate_predictions(part, fold, frame)
            part["run_id"] = directory.name
            record = {"fold": fold, "run_id": directory.name, "artifact": directory.name,
                "best_epoch": 2, "completed_epochs": 3, "optimizer_updates": 6, "amp_skips": 0,
                "measured_epoch_seconds": 1., "metrics": cv.named_metrics(part.age_years, part.prediction)}
            parts.append(part)
            records.append(record)
            folds[str(directory)] = (record, part)
            bundles[str(directory)] = ({}, {"run_id": directory.name, "restored_payloads": 10})
            state["jobs"][directory.name] = {"status": "reused" if fold == 0 else "complete", "directory": str(directory)}
        result = cv.model_oof(str(spec_path), variant, records, parts, frame)
        oofs[variant] = {**result, "directory": str(root/"aggregates"/variant)}
    cv.study_summary(str(spec_path), oofs)
    (root/"status.json").write_text(json.dumps(state))
    monkeypatch.setattr(verifier, "verify_cv", lambda *args, **kw: (spec, None, {}))
    monkeypatch.setattr(verifier, "cv_config", lambda *args: {})
    monkeypatch.setattr(verifier, "load_global_inputs", lambda _: global_inputs)
    monkeypatch.setattr(verifier, "validate_fold", lambda directory, *args: folds[str(directory)])
    monkeypatch.setattr(verifier, "verified_bundle", lambda directory, *args: bundles[str(directory)])
    monkeypatch.setattr(verifier.subprocess, "check_output", lambda _: spec_path.read_bytes())
    monkeypatch.setattr(verifier, "configure_storage", lambda: None)
    class Cloud:
        def run(self, path):
            return type("Run", (), {"state": "finished"})()
    secret = tmp_path/".secrets"
    secret.mkdir()
    (secret/"wandb-api-key").write_text("synthetic-key")
    # W&B import remains behind the project's storage configuration; no remote calls.
    with patch.dict(os.environ):
        from dental_age.tracking import configure_storage
        configure_storage()
        import wandb
    monkeypatch.setattr(wandb, "Api", lambda **kw: Cloud())
    output = tmp_path/"verification.json"
    monkeypatch.setattr(verifier.sys, "argv", ["verify", "--spec", str(spec_path), "--output", str(output)])
    monkeypatch.chdir(tmp_path)
    verifier.main()
    report = json.loads(output.read_text())
    assert report["all_passed"] and report["development_images"] == 60
    assert report["restored_payloads"] == 141 and len(report["cloud_states"]) == 15
