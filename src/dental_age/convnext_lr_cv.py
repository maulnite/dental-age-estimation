"""Five-fold continuation of the frozen low-LR recipe, with immutable fold-0 reuse."""
import json
from pathlib import Path

import numpy as np
import pandas as pd

from .backbone_reporting import paired_group_bootstrap
from .backbone_study import atomic_json, checked_payload
from .convnext_lr import MODELS, SCOPE, followup_config, verify_followup
from .cross_validation import _same_metrics, combine_predictions, named_metrics, validate_predictions
from .data import load_config
from .metrics import regression_metrics, subgroup_metrics
from .provenance import environment, file_hash, git_state, utc_now, write_json
from .tracking import log_files, start_run


def verify_cv(path, require_reuse=True):
    spec = load_config(path)
    parent, study = verify_followup(spec["source_followup"])
    if file_hash(spec["source_followup"]) != spec["source_followup_sha256"]:
        raise ValueError("Frozen fold-0 protocol changed")
    if (spec["seed"] != 20260903 or spec["models"] != MODELS
            or spec["folds"] != list(range(5)) or spec["new_training_folds"] != [1, 2, 3, 4]
            or spec["holdout_evaluated"] or spec["concurrent_training_processes"] != 1
            or spec["backbone_lr"] != parent["backbone_lr"] or spec["head_lr"] != parent["head_lr"]
            or spec["bootstrap_draws"] != 1000 or spec["changed_factors"] != ["backbone_and_pretraining_identity"]):
        raise ValueError("CV requires two matched recipes, five folds, eight new jobs and seed 20260903")
    if not Path(spec["output"]).resolve().is_relative_to(Path.cwd().resolve() / "runs"):
        raise ValueError("CV output must stay inside project runs/")
    for name, digest in spec["source_sha256"].items():
        if file_hash(name) != digest:
            raise ValueError(f"Frozen CV source changed: {name}")
    for model in MODELS:
        record = spec["fold0"][model]
        result, _ = checked_payload(record["directory"], SCOPE)
        if (file_hash(Path(record["directory"]) / "checksums.json") != record["checksums_sha256"]
                or result["run_id"] != record["run_id"] or result["artifact"] != record["artifact"]):
            raise ValueError("Pinned low-LR fold-0 result changed")
    if require_reuse:
        reuse = spec["reuse_verification"]
        if not reuse or file_hash(reuse["path"]) != reuse["sha256"]:
            raise ValueError("CV reuse verification is missing or changed")
        proof = json.loads(Path(reuse["path"]).read_text())
        if (not proof["all_passed"] or proof["source_sha256"] != spec["source_sha256"]
                or proof["source_followup_sha256"] != spec["source_followup_sha256"]
                or proof["environment"]["packages"] != environment()["packages"]):
            raise ValueError("CV reuse source/environment/computation verification differs")
    return spec, parent, study


def cv_config(path, model_id, fold, require_reuse=True):
    spec, _, _ = verify_cv(path, require_reuse)
    if model_id not in spec["models"] or fold not in spec["folds"]:
        raise ValueError("Unregistered CV model/fold")
    config = followup_config(spec["source_followup"], model_id)
    if fold == 0:
        return config  # Immutable existing config; never rebrand the completed fold.
    old_control = config["research"]["control"]
    config.update(name=f"convnext-lr-cv-{model_id}", validation_fold=fold,
                  reference="07B-harmonized-low-LR-fivefold",
                  deviation="Continue the verified fold-0 low-LR recipe on frozen folds 1-4.")
    config["research"].update(family="convnext-lr-fivefold", study=spec["name"],
                              study_config=str(path), study_sha256=file_hash(path),
                              changed_factors=spec["changed_factors"],
                              source_sha256={**config["research"]["source_sha256"], **spec["source_sha256"]},
                              control=spec["fold0"][model_id],
                              control_role="same_recipe_fold0_lineage_not_a_fold_matched_validation_control",
                              motivating_fold0_equal_lr_control=old_control)
    config["tracking"]["group"] = spec["name"]
    return config


def scientific_recipe(config):
    """Fields affecting fitting; validation fold is the sole continuation variable."""
    return {key: config[key] for key in ("seed", "data", "image", "model", "training", "execution")}


def cv_jobs(spec):
    return [(f"lower-lr-{model}-f{fold}", model, fold) for model in spec["models"] for fold in spec["folds"]]


def validate_cv_fold(directory, config, manifest):
    """Validate any frozen fold using the unchanged low-LR trainer's output contract."""
    directory = Path(directory)
    result, checksums = checked_payload(directory, SCOPE)
    required = {"best.pt", "last.pt", "config.json", "provenance.json", "history.csv",
                "validation_predictions.csv", "best-metrics.json", "subgroup-metrics.json",
                "dummy-validation.json", "optimizer-specification.json"}
    if not required.issubset(checksums):
        raise ValueError("Incomplete CV scientific bundle")
    if json.loads((directory / "config.json").read_text()) != {**config, "scope": SCOPE}:
        raise ValueError("CV fold differs from frozen resolved configuration")
    provenance = json.loads((directory / "provenance.json").read_text())
    if provenance["git"]["dirty"] or provenance["source_sha256"] != config["research"]["source_sha256"]:
        raise ValueError("Dirty or changed CV scientific sources")
    if provenance["environment"]["packages"] != environment()["packages"]:
        raise ValueError("CV runtime packages differ")
    if provenance["manifest_sha256"] != file_hash(Path(config["data"]["prepared_dir"]) / "development.csv"):
        raise ValueError("CV development manifest changed")
    fold = config["validation_fold"]
    train = manifest.loc[manifest.cv_fold != fold]
    expected_standardization = {"mean": float(train.age_years.mean()), "std": float(train.age_years.std(ddof=1))}
    if provenance["target_standardization"] != expected_standardization:
        raise ValueError("Target standardization did not use only this fold's training labels")
    predictions = validate_predictions(pd.read_csv(directory / "validation_predictions.csv"), fold, manifest)
    metrics = regression_metrics(predictions.age_years, predictions.prediction)
    if not _same_metrics(metrics, result["best_metrics"]) or not _same_metrics(metrics, json.loads((directory / "best-metrics.json").read_text())):
        raise ValueError("CV metrics do not match numeric predictions")
    if not _same_metrics(regression_metrics(predictions.age_years, predictions.dummy_prediction), json.loads((directory / "dummy-validation.json").read_text())):
        raise ValueError("Incorrect training-only CV dummy")
    history = pd.read_csv(directory / "history.csv")
    settings = config["training"]
    if history.epoch.tolist() != list(range(1, result["epochs"] + 1)) or (history.optimizer_steps <= 0).any():
        raise ValueError("Incomplete CV epochs or no real updates")
    best, selected, bad = float("inf"), None, 0
    for row in history.itertuples():
        if bad >= settings["patience"]:
            raise ValueError("CV continued after the stopping rule")
        if row.val_mae < best - 1e-4:
            best, selected, bad = row.val_mae, row.epoch, 0
        else:
            bad += 1
        for value, initial in ((row.learning_rate, settings["backbone_learning_rate"]),
                               (row.head_learning_rate, settings["learning_rate"])):
            expected = settings["min_lr"] + .5 * (initial - settings["min_lr"]) * (1 + np.cos(np.pi * row.epoch / settings["epochs"]))
            if not np.isclose(value, expected, rtol=1e-9, atol=1e-12):
                raise ValueError("CV cosine schedule differs")
    if (selected != result["best_epoch"] or not np.isclose(best, metrics["mae"], rtol=1e-8, atol=1e-9)
            or result["epochs"] > settings["epochs"]
            or (result["epochs"] < settings["epochs"] and bad < settings["patience"])):
        raise ValueError("CV selection/epoch budget differs")
    predictions["run_id"] = result["run_id"]
    return {"fold": fold, "model_id": config["model"]["id"], "run_id": result["run_id"],
            "artifact": result["artifact"], "wandb_url": result["wandb_url"], "directory": str(directory),
            "git": provenance["git"], "train_n": len(train), "validation_n": len(predictions),
            "best_epoch": selected, "completed_epochs": result["epochs"],
            "optimizer_updates": int(history.optimizer_steps.sum()), "amp_skips": int(history.amp_skipped_steps.sum()),
            "measured_epoch_seconds": float(history.seconds.sum()),
            "prediction_std": float(predictions.prediction.to_numpy(dtype=np.float64).std()),
            "minimum_epoch_prediction_std": float(history.val_prediction_std.min()),
            "metrics": named_metrics(predictions.age_years, predictions.prediction)}, predictions


def publish(path, directory, names, artifact_name, scope, inputs, summary, model_id=None):
    spec, _, _ = verify_cv(path)
    directory = Path(directory)
    config = cv_config(path, model_id or spec["models"][0], 1)
    config["scope"] = scope
    config.pop("validation_fold", None)
    config["validation_folds"] = spec["folds"]
    if model_id is None:
        config["summary_models"] = spec["models"]
    write_json(directory / "config.json", config)
    write_json(directory / "protocol.json", spec)
    write_json(directory / "provenance.json", {"created_at": utc_now(), "git": git_state(),
               "environment": environment(), "spec_sha256": file_hash(path),
               "source_sha256": config["research"]["source_sha256"],
               "manifest_sha256": file_hash(Path(config["data"]["prepared_dir"]) / "development.csv")})
    names = list(names) + ["config.json", "protocol.json", "provenance.json"]
    write_json(directory / "checksums.json", {name: file_hash(directory / name) for name in names})
    with start_run(config, directory, "cross-validation", artifact_name) as run:
        for artifact, kind in inputs:
            run.use_artifact(artifact, type=kind)
        run.summary.update({**summary, "holdout_evaluated": False})
        artifact = log_files(run, artifact_name, "cross-validation", [directory / name for name in names + ["checksums.json"]],
                             metadata={"scope": scope, "family": spec["name"]})
        artifact.wait()
        result = {"status": "complete", "scope": scope, "run_id": run.id, "wandb_url": run.url,
                  "artifact": artifact.qualified_name, "holdout_evaluated": False}
    atomic_json(directory / "result.json", result)
    return result


def model_oof(path, model_id, records, parts, manifest):
    spec, _, _ = verify_cv(path)
    if model_id not in spec["models"] or sorted(r["fold"] for r in records) != list(range(5)):
        raise ValueError("Model OOF requires all five registered fold records")
    oof = combine_predictions(parts, manifest)
    directory = Path(spec["output"]) / "aggregates" / model_id
    if directory.exists():
        result, _ = checked_payload(directory, "validation-selected-development-oof")
        saved = pd.read_csv(directory / "oof_predictions.csv")
        aligned = combine_predictions([saved.loc[saved.cv_fold == f] for f in range(5)], manifest)
        if not np.allclose(aligned.prediction, oof.prediction, rtol=0, atol=1e-10):
            raise ValueError("Existing CV OOF differs from revalidated folds")
        if not _same_metrics(named_metrics(aligned.age_years, aligned.prediction), json.loads((directory / "metrics.json").read_text())["model"]):
            raise ValueError("Existing CV OOF metrics changed")
        return result
    directory.mkdir(parents=True)
    oof.to_csv(directory / "oof_predictions.csv", index=False)
    metrics = {"scope": "validation-selected-development-oof", "model_id": model_id,
               "seed": spec["seed"], "holdout_evaluated": False,
               "model": named_metrics(oof.age_years, oof.prediction),
               "train_median_dummy": named_metrics(oof.age_years, oof.dummy_prediction),
               "coverage": {"development_images": len(oof), "unique_predictions": oof.sample_id.nunique(),
                            "fold_counts": {str(k): int(v) for k, v in oof.cv_fold.value_counts().sort_index().items()},
                            "group_fold_overlap": 0},
               "fold_mae_mean": float(np.mean([r["metrics"]["mae"] for r in records])),
               "fold_mae_sample_std": float(np.std([r["metrics"]["mae"] for r in records], ddof=1))}
    write_json(directory / "metrics.json", metrics)
    write_json(directory / "subgroup-metrics.json", subgroup_metrics(oof))
    write_json(directory / "input-runs.json", records)
    pd.DataFrame([{**{k: r[k] for k in ("fold", "run_id", "best_epoch", "completed_epochs", "optimizer_updates", "amp_skips", "measured_epoch_seconds")},
                   **r["metrics"]} for r in records]).to_csv(directory / "fold_metrics.csv", index=False)
    return publish(path, directory, ["oof_predictions.csv", "metrics.json", "subgroup-metrics.json", "input-runs.json", "fold_metrics.csv"],
                   f"{spec['name']}-{model_id}-oof", metrics["scope"], [(r["artifact"], "model") for r in records],
                   {**{f"oof/{k}": v for k, v in metrics["model"].items() if v is not None}, "completed_folds": 5, "model_id": model_id}, model_id=model_id)


def study_summary(path, results, records, manifest):
    spec, _, _ = verify_cv(path)
    directory = Path(spec["output"]) / "aggregate"
    directory.mkdir(exist_ok=False)
    rows, predictions = [], {}
    for model in spec["models"]:
        source = Path(results[model]["directory"])
        result, _ = checked_payload(source, "validation-selected-development-oof")
        oof = pd.read_csv(source / "oof_predictions.csv")
        oof = combine_predictions([oof.loc[oof.cv_fold == f] for f in range(5)], manifest)
        metrics = named_metrics(oof.age_years, oof.prediction)
        predictions[model] = oof.prediction.to_numpy()
        rows.append({"model_id": model, "seed": spec["seed"], **metrics, "wandb_url": result["wandb_url"],
                     "completed_epochs": sum(r["completed_epochs"] for r in records[model]),
                     "optimizer_updates": sum(r["optimizer_updates"] for r in records[model]),
                     "amp_skips": sum(r["amp_skips"] for r in records[model])})
    pd.DataFrame(rows).to_csv(directory / "oof-comparison.csv", index=False)
    columns = ["sample_id", "age_years", "source", "age_bin", "group_id", "cv_fold"]
    frame = manifest[columns].copy()
    bootstrap, residual, error = paired_group_bootstrap(frame, predictions, spec["seed"], spec["bootstrap_draws"])
    pd.DataFrame(bootstrap).to_csv(directory / "paired-error-bootstrap.csv", index=False)
    residual.to_csv(directory / "residual-correlation.csv", index_label="model_id")
    error.to_csv(directory / "absolute-error-correlation.csv", index_label="model_id")
    frame.assign(**{f"prediction_{m}": p for m, p in predictions.items()}).to_csv(directory / "combined_oof_predictions.csv", index=False)
    write_json(directory / "input-results.json", results)
    report = ["# Matched low-LR ConvNeXt five-fold comparison", "", "Seed 20260903; 1,727 development images; holdout excluded.",
              "Backbone LR 3e-5, head LR 2e-4; shared standardized head/target.", "",
              "| Model | OOF MAE | RMSE | R² | Macro MAE | 45+ macro MAE |", "| :-- | --: | --: | --: | --: | --: |"]
    for row in rows:
        report.append(f"| {row['model_id']} | {row['mae']:.4f} | {row['rmse']:.4f} | {row['r2']:.4f} | {row['macro_mae']:.4f} | {row['tail_45plus_macro_mae']:.4f} |")
    report += ["", "Validation-selected development estimates after fold-0 recipe exploration; not an independent confirmatory test.",
               "Five folds are not training-seed replicas. Bootstrap intervals condition on these fitted predictions.",
               "The original native-head/common-LR ranking is a separate family. No five-fold LR-effect claim is made.",
               "No ensemble weights, stage-08 training or additional seeds are launched by this controller.", ""]
    (directory / "report.md").write_text("\n".join(report))
    names = ["oof-comparison.csv", "paired-error-bootstrap.csv", "residual-correlation.csv", "absolute-error-correlation.csv",
             "combined_oof_predictions.csv", "input-results.json", "report.md"]
    return publish(path, directory, names, spec["name"], "matched-low-lr-fivefold-development",
                   [(r["artifact"], "cross-validation") for r in results.values()],
                   {"models": 2, "fold_results": 10, "reused_fold_results": 2, "new_training_jobs": 8, "training_seed_count": 1})
