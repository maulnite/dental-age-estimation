import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import yaml

import dental_age.convnext_lr_cv as cv
from dental_age.convnext_lr import SCOPE
from dental_age.metrics import age_bins, regression_metrics
from dental_age.provenance import environment, file_hash, write_json


def test_cv_queue_reuses_exactly_two_folds_and_trains_eight_unique_jobs():
    spec = {"models": cv.MODELS, "folds": list(range(5))}
    queue = cv.cv_jobs(spec)
    assert len(queue) == len({key for key, _, _ in queue}) == 10
    assert sum(fold == 0 for _, _, fold in queue) == 2
    assert sum(fold != 0 for _, _, fold in queue) == 8
    assert [(model, fold) for _, model, fold in queue] == [(m, f) for m in cv.MODELS for f in range(5)]


def test_new_fold_configs_preserve_fitting_recipe_and_fold0_config_without_rebranding(monkeypatch):
    spec = yaml.safe_load(Path("configs/convnext-lr-cv.yaml").read_text())

    def original(_, model):
        config = yaml.safe_load(Path("configs/baseline.yaml").read_text())
        config["training"]["backbone_learning_rate"] = 3e-5
        config["model"] = {"id": model, "family": "diagnostic"}
        config["execution"] = {"pixel_cache": {"audit": "pinned"}}
        config["research"] = {"source_sha256": {}, "control": {"artifact": "prior-fold0:v0"}}
        return config

    monkeypatch.setattr(cv, "verify_cv", lambda *args: (spec, {}, {}))
    monkeypatch.setattr(cv, "followup_config", original)
    for model in cv.MODELS:
        base = original(None, model)
        assert cv.cv_config("configs/convnext-lr-cv.yaml", model, 0) == base
        for fold in range(1, 5):
            config = cv.cv_config("configs/convnext-lr-cv.yaml", model, fold)
            assert cv.scientific_recipe(config) == cv.scientific_recipe(base)
            assert config["validation_fold"] == fold
            assert config["research"]["control"]["run_id"] == spec["fold0"][model]["run_id"]
            assert "not_a_fold_matched" in config["research"]["control_role"]
            assert config["research"]["motivating_fold0_equal_lr_control"] == base["research"]["control"]


@pytest.mark.parametrize("change", ["seed", "missing-fold", "extra-model", "head-lr", "source"])
def test_cv_guard_rejects_scope_expansion_missing_folds_and_source_drift(tmp_path, monkeypatch, change):
    config = yaml.safe_load(Path("configs/convnext-lr-cv.yaml").read_text())
    parent = tmp_path / "parent.yaml"
    parent.write_text("{}")
    source = tmp_path / "source.py"
    source.write_text("original")
    config.update(source_followup=str(parent), source_followup_sha256=file_hash(parent),
                  source_sha256={str(source): file_hash(source)})
    monkeypatch.setattr(cv, "verify_followup", lambda _: ({"backbone_lr": 3e-5, "head_lr": 2e-4}, {}))
    if change == "seed":
        config["seed"] += 1
    elif change == "missing-fold":
        config["folds"] = [0, 1, 2, 3]
    elif change == "extra-model":
        config["models"].append("extra")
    elif change == "head-lr":
        config["head_lr"] = 3e-4
    else:
        source.write_text("changed")
    path = tmp_path / "spec.yaml"
    path.write_text(yaml.safe_dump(config))
    with pytest.raises(ValueError, match="five folds|source changed"):
        cv.verify_cv(path, require_reuse=False)


def synthetic_fold(tmp_path):
    manifest = pd.DataFrame({"sample_id": [f"synthetic-{i}" for i in range(10)],
                             "source": ["fkg_ub"] * 10, "age_years": [8., 14., 22., 36., 52., 65., 10., 19., 33., 47.],
                             "cv_fold": list(range(5)) * 2, "group_id": [f"g{i}" for i in range(10)]})
    manifest["age_bin"] = age_bins(manifest.age_years)
    manifest.to_csv(tmp_path / "development.csv", index=False)
    fold = 2
    train = manifest.loc[manifest.cv_fold != fold]
    val = manifest.loc[manifest.cv_fold == fold].copy()
    val["prediction"] = val.age_years + 1
    directory = tmp_path / "run"
    directory.mkdir()
    config = {"validation_fold": fold, "data": {"prepared_dir": str(tmp_path)}, "model": {"id": "synthetic"},
              "research": {"source_sha256": {"test": "test"}},
              "training": {"epochs": 20, "patience": 5, "learning_rate": 2e-4, "backbone_learning_rate": 3e-5, "min_lr": 1e-6}}
    metrics = regression_metrics(val.age_years, val.prediction)
    write_json(directory / "config.json", {**config, "scope": SCOPE})
    write_json(directory / "result.json", {"status": "complete", "scope": SCOPE, "holdout_evaluated": False,
               "artifact": "synthetic:v0", "run_id": "synthetic", "wandb_url": "https://example.invalid",
               "epochs": 6, "best_epoch": 1, "best_metrics": metrics})
    write_json(directory / "provenance.json", {"git": {"dirty": False}, "source_sha256": config["research"]["source_sha256"],
               "environment": environment(), "manifest_sha256": file_hash(tmp_path / "development.csv"),
               "target_standardization": {"mean": float(train.age_years.mean()), "std": float(train.age_years.std(ddof=1))}})
    val.drop(columns="group_id").to_csv(directory / "validation_predictions.csv", index=False)
    write_json(directory / "best-metrics.json", metrics)
    write_json(directory / "dummy-validation.json", regression_metrics(val.age_years, np.full(len(val), train.age_years.median())))
    rows = []
    for epoch in range(1, 7):
        schedule = lambda initial: 1e-6 + .5 * (initial - 1e-6) * (1 + np.cos(np.pi * epoch / 20))
        rows.append({"epoch": epoch, "optimizer_steps": 1, "amp_skipped_steps": 0, "val_mae": metrics["mae"],
                     "learning_rate": schedule(3e-5), "head_learning_rate": schedule(2e-4), "seconds": 1., "val_prediction_std": .5})
    pd.DataFrame(rows).to_csv(directory / "history.csv", index=False)
    for name in ["best.pt", "last.pt", "subgroup-metrics.json", "optimizer-specification.json"]:
        (directory / name).write_text("synthetic placeholder, no model data")
    update_checksums(directory)
    return directory, config, manifest


def update_checksums(directory):
    write_json(directory / "checksums.json", {p.name: file_hash(p) for p in directory.iterdir()
               if p.name not in {"result.json", "checksums.json"}})


def test_cv_validator_uses_requested_fold_not_fold_zero(tmp_path):
    directory, config, manifest = synthetic_fold(tmp_path)
    record, predictions = cv.validate_cv_fold(directory, config, manifest)
    assert record["fold"] == 2 and record["validation_n"] == 2
    assert set(predictions.sample_id) == {"synthetic-2", "synthetic-7"}


@pytest.mark.parametrize("change", ["standardization-leak", "wrong-fold", "scheduler"])
def test_cv_validator_rejects_well_checksummed_leakage_wrong_membership_and_wrong_schedule(tmp_path, change):
    directory, config, manifest = synthetic_fold(tmp_path)
    if change == "standardization-leak":
        p = directory / "provenance.json"
        provenance = json.loads(p.read_text())
        provenance["target_standardization"] = {"mean": float(manifest.age_years.mean()), "std": float(manifest.age_years.std(ddof=1))}
        write_json(p, provenance)
    elif change == "wrong-fold":
        p = directory / "validation_predictions.csv"
        frame = pd.read_csv(p)
        frame["sample_id"] = ["synthetic-0", "synthetic-5"]
        frame.to_csv(p, index=False)
    else:
        p = directory / "history.csv"
        frame = pd.read_csv(p)
        frame.loc[0, "head_learning_rate"] = 3e-4
        frame.to_csv(p, index=False)
    update_checksums(directory)
    with pytest.raises(ValueError, match="standardization|membership|schedule"):
        cv.validate_cv_fold(directory, config, manifest)


def test_complete_oof_and_summary_publication_align_models_and_keep_correct_model_metadata(tmp_path, monkeypatch):
    _, _, manifest = synthetic_fold(tmp_path)
    batch = tmp_path / "cv"
    batch.mkdir()
    spec = {"name": "synthetic-cv", "output": str(batch), "models": cv.MODELS,
            "folds": list(range(5)), "seed": 20260903, "bootstrap_draws": 1000}
    spec_path = tmp_path / "spec.yaml"
    spec_path.write_text(yaml.safe_dump(spec))
    configs = []

    class Run:
        def __init__(self, config):
            configs.append(config)
            self.id, self.url, self.summary = f"synthetic-{len(configs)}", "https://example.invalid", {}

        def __enter__(self):
            return self

        def __exit__(self, *args):
            pass

        def use_artifact(self, *args, **kwargs):
            pass

    class Artifact:
        qualified_name = "synthetic-artifact:v0"

        def wait(self):
            pass

    monkeypatch.setattr(cv, "verify_cv", lambda *args: (spec, {}, {}))
    monkeypatch.setattr(cv, "cv_config", lambda path, model, fold: {"model": {"id": model},
                        "research": {"source_sha256": {}}, "data": {"prepared_dir": str(tmp_path)}})
    monkeypatch.setattr(cv, "start_run", lambda config, *args: Run(config))
    monkeypatch.setattr(cv, "log_files", lambda *args, **kwargs: Artifact())
    records, results = {}, {}
    for offset, model in enumerate(cv.MODELS, start=1):
        records[model], parts = [], []
        for fold in range(5):
            part = cv.validate_predictions(manifest.loc[manifest.cv_fold == fold].assign(prediction=lambda x: x.age_years + offset), fold, manifest)
            parts.append(part)
            records[model].append({"fold": fold, "run_id": f"{model}-{fold}", "artifact": "synthetic:v0",
                                   "best_epoch": 1, "completed_epochs": 1, "optimizer_updates": 1,
                                   "amp_skips": 0, "measured_epoch_seconds": 1.,
                                   "metrics": cv.named_metrics(part.age_years, part.prediction)})
        result = cv.model_oof(spec_path, model, records[model], parts[::-1], manifest)
        directory = batch / "aggregates" / model
        results[model] = {**result, "directory": str(directory)}
        metrics = json.loads((directory / "metrics.json").read_text())
        assert metrics["coverage"]["development_images"] == len(manifest)
        assert metrics["model"]["mae"] == offset
        assert configs[-1]["model"]["id"] == model
    result = cv.study_summary(spec_path, results, records, manifest)
    assert result["status"] == "complete"
    table = pd.read_csv(batch / "aggregate/oof-comparison.csv")
    assert table.mae.tolist() == [1., 2.]
    combined = pd.read_csv(batch / "aggregate/combined_oof_predictions.csv")
    assert combined.sample_id.tolist() == manifest.sample_id.tolist()
    assert configs[-1]["summary_models"] == cv.MODELS
    intervals = pd.read_csv(batch / "aggregate/paired-error-bootstrap.csv")
    assert intervals.mae_difference.iloc[0] == 1
