"""Validate frozen baseline folds and build a development-only OOF bundle."""
import copy
import hashlib
import json
import subprocess
from pathlib import Path

import numpy as np
import pandas as pd

from .data import load_config
from .metrics import age_bins, regression_metrics, subgroup_metrics
from .provenance import environment, file_hash, git_state, utc_now, write_json
from .tracking import log_files, start_run


def verify_protocol(plan, execution=None):
    checks = {
        plan["baseline_config"]: plan["baseline_config_sha256"],
        "src/dental_age/training.py": execution["training_source_sha256"] if execution else plan["training_source_sha256"],
        "src/dental_age/metrics.py": plan["metrics_source_sha256"],
    }
    config = load_config(plan["baseline_config"])
    manifest = Path(config["data"]["prepared_dir"]) / config["data"]["manifest"]
    checks[str(manifest)] = plan["development_manifest_sha256"]
    if execution:
        checks[execution["source_protocol"]] = execution["source_protocol_sha256"]
        checks["src/dental_age/pixel_cache.py"] = execution["cache_source_sha256"]
        checks[execution["pixel_cache"]["audit"]] = execution["pixel_cache"]["audit_sha256"]
        checks[execution["equivalence_proof"]["path"]] = execution["equivalence_proof"]["sha256"]
        if execution["folds"] != [3, 4]:
            raise ValueError("The execution amendment is restricted to folds 3 and 4")
        audit = json.loads(Path(execution["pixel_cache"]["audit"]).read_text())
        if not audit["all_resized_pixels_verified"] or audit["source_manifest_sha256"] != plan["development_manifest_sha256"]:
            raise ValueError("Preprocessing cache equivalence or source identity differs")
        proof = json.loads(Path(execution["equivalence_proof"]["path"]).read_text())
        if not proof["all_tensors_identical"] or not proof["labels_and_order_identical"] or proof["cache_audit_sha256"] != execution["pixel_cache"]["audit_sha256"]:
            raise ValueError("Augmented input equivalence has not been verified")
    for name, expected in checks.items():
        if file_hash(name) != expected:
            raise ValueError(f"Frozen protocol changed: {name}")
    if plan["folds"] != list(range(5)):
        raise ValueError("This study requires all five frozen folds")
    return config


def named_metrics(y, prediction):
    result = regression_metrics(y, prediction)
    result["tail_45plus_macro_mae"] = result.pop("adult_tail_macro_mae")
    frame = pd.DataFrame({"age_bin": age_bins(np.asarray(y)), "ae": np.abs(np.asarray(prediction) - np.asarray(y))})
    per_bin = frame.groupby("age_bin", observed=True).ae.mean()
    tail = per_bin.loc[per_bin.index.isin(["30–45", "45–60", "60+"])]
    result["historical_tail_30plus_macro_mae"] = float(tail.mean()) if len(tail) else None
    return result


def validate_predictions(predictions, fold, manifest):
    """Return manifest-ordered predictions, rejecting missing, extra or relabelled IDs."""
    required = {"sample_id", "source", "age_years", "age_bin", "cv_fold", "prediction"}
    if not required.issubset(predictions):
        raise ValueError("Missing required validation prediction columns")
    if manifest.sample_id.duplicated().any():
        raise ValueError("Duplicate sample IDs in development manifest")
    if manifest.groupby("group_id").cv_fold.nunique().gt(1).any():
        raise ValueError("A development group spans validation folds")
    expected = manifest.loc[manifest.cv_fold == fold].copy()
    if not len(expected) or predictions.sample_id.duplicated().any():
        raise ValueError("Empty fold or duplicate validation predictions")
    if len(predictions) != len(expected) or set(predictions.sample_id) != set(expected.sample_id):
        raise ValueError("Validation membership differs from the frozen fold")
    aligned = predictions.set_index("sample_id").loc[expected.sample_id]
    for column in ("source", "age_bin"):
        if not np.array_equal(aligned[column].astype(str).to_numpy(), expected[column].astype(str).to_numpy()):
            raise ValueError(f"Prediction labels changed: {column}")
    if not np.array_equal(aligned.cv_fold.to_numpy(), expected.cv_fold.to_numpy()):
        raise ValueError("Prediction fold labels changed")
    if not np.allclose(aligned.age_years, expected.age_years, rtol=0, atol=1e-10):
        raise ValueError("Prediction ages changed")
    if not np.isfinite(aligned.prediction.to_numpy(dtype=float)).all():
        raise ValueError("Non-finite validation predictions")
    result = expected[["sample_id", "source", "age_years", "age_bin", "group_id", "cv_fold"]].copy()
    result["prediction"] = aligned.prediction.to_numpy(dtype=float)
    result["dummy_prediction"] = float(manifest.loc[manifest.cv_fold != fold, "age_years"].median())
    return result


def _same_metrics(actual, expected):
    return actual.keys() == expected.keys() and all(
        actual[key] is None and expected[key] is None or
        actual[key] is not None and expected[key] is not None and
        np.isclose(actual[key], expected[key], rtol=1e-8, atol=1e-9)
        for key in actual)


def validate_fold(directory, fold, config, manifest, plan, execution=None):
    directory = Path(directory).resolve()
    root = Path.cwd().resolve()
    if not directory.is_relative_to(root):
        raise ValueError("Fold outputs must stay in the project workspace")
    result = json.loads((directory / "result.json").read_text())
    if result.get("status") != "complete" or result.get("scope") != "development-baseline":
        raise ValueError("Expected a completed scientific fold, not a smoke run")
    if result.get("holdout_evaluated") is not False or not result.get("artifact"):
        raise ValueError("Expected development-only training with a cloud model bundle")
    expected_config = copy.deepcopy(config)
    expected_config.update(validation_fold=fold, scope="development-baseline")
    cached = execution is not None and fold in execution["folds"]
    if cached:
        expected_config["execution"] = {"pixel_cache": execution["pixel_cache"]}
    saved_config = json.loads((directory / "config.json").read_text())
    if saved_config != expected_config:
        raise ValueError("Fold configuration differs from the frozen baseline")
    checksums = json.loads((directory / "checksums.json").read_text())
    required = {"config.json", "provenance.json", "history.csv", "best-metrics.json",
                "subgroup-metrics.json", "dummy-validation.json", "validation_predictions.csv", "best.pt", "last.pt"}
    if not required.issubset(checksums):
        raise ValueError("Incomplete scientific fold artifact manifest")
    for name, expected in checksums.items():
        path = (directory / name).resolve()
        if not path.is_relative_to(directory) or not path.is_file() or file_hash(path) != expected:
            raise ValueError(f"Fold artifact integrity failure: {Path(name).name}")
    provenance = json.loads((directory / "provenance.json").read_text())
    if provenance.get("manifest_sha256") != plan["development_manifest_sha256"]:
        raise ValueError("Fold used a different development manifest")
    if provenance["git"]["dirty"]:
        raise ValueError("Fold started with an uncommitted Git state")
    for source, digest in (("src/dental_age/training.py", execution["training_source_sha256"] if cached else plan["training_source_sha256"]),
                           ("src/dental_age/metrics.py", plan["metrics_source_sha256"])):
        content = subprocess.check_output(["git", "show", f"{provenance['git']['commit']}:{source}"])
        if hashlib.sha256(content).hexdigest() != digest:
            raise ValueError("Fold training or metric implementation differs")
    predictions = validate_predictions(pd.read_csv(directory / "validation_predictions.csv"), fold, manifest)
    metrics = regression_metrics(predictions.age_years, predictions.prediction)
    if not _same_metrics(metrics, result["best_metrics"]) or not _same_metrics(metrics, json.loads((directory / "best-metrics.json").read_text())):
        raise ValueError("Saved metrics differ from validation predictions")
    dummy = regression_metrics(predictions.age_years, predictions.dummy_prediction)
    if not _same_metrics(dummy, json.loads((directory / "dummy-validation.json").read_text())):
        raise ValueError("Dummy baseline differs from the training-fold median")
    history = pd.read_csv(directory / "history.csv")
    if list(history.epoch) != list(range(1, result["epochs"] + 1)) or (history.optimizer_steps <= 0).any():
        raise ValueError("Incomplete training history or an epoch without optimizer updates")
    selected = history.loc[history.epoch == result["best_epoch"]]
    if len(selected) != 1 or not np.isclose(selected.val_mae.iloc[0], metrics["mae"], rtol=1e-8, atol=1e-9):
        raise ValueError("Selected checkpoint does not match the training history")
    record = {"fold": fold, "directory": str(directory.relative_to(root)),
              "run_id": provenance["run_id"], "wandb_url": result["wandb_url"],
              "artifact": result["artifact"], "git": provenance["git"],
              "train_n": len(manifest) - len(predictions), "validation_n": len(predictions),
              "best_epoch": result["best_epoch"], "completed_epochs": result["epochs"],
              "measured_epoch_seconds": float(history.seconds.sum()),
              "checksums": checksums, "pixel_cache": execution["pixel_cache"] if cached else None,
              "metrics": named_metrics(predictions.age_years, predictions.prediction)}
    predictions["run_id"] = provenance["run_id"]
    return record, predictions


def combine_predictions(parts, manifest):
    combined = pd.concat(parts, ignore_index=True)
    if combined.sample_id.duplicated().any() or len(combined) != len(manifest) or set(combined.sample_id) != set(manifest.sample_id):
        raise ValueError("OOF predictions must cover every development image exactly once")
    if set(combined.cv_fold) != set(range(5)):
        raise ValueError("OOF predictions must include all five validation folds")
    # Validate labels and fold membership again at the final concatenation boundary.
    for fold in range(5):
        validate_predictions(combined.loc[combined.cv_fold == fold], fold, manifest)
    return combined.set_index("sample_id").loc[manifest.sample_id].reset_index()


def aggregate_folds(plan, directories, manifest, execution=None):
    config = verify_protocol(plan, execution)
    if set(directories) != set(range(5)):
        raise ValueError("Five completed fold directories are required")
    records, parts = [], []
    for fold in range(5):
        record, predictions = validate_fold(directories[fold], fold, config, manifest, plan, execution)
        records.append(record)
        parts.append(predictions)
    oof = combine_predictions(parts, manifest)
    output = Path(plan["output"]) / "aggregate"
    output.mkdir(parents=True, exist_ok=False)
    oof.to_csv(output / "oof_predictions.csv", index=False)
    fold_rows = [{**{k: r[k] for k in ("fold", "run_id", "train_n", "validation_n", "best_epoch", "completed_epochs", "measured_epoch_seconds")},
                  **r["metrics"]} for r in records]
    pd.DataFrame(fold_rows).to_csv(output / "fold_metrics.csv", index=False)
    metrics = {"scope": "validation-selected-development-oof", "holdout_evaluated": False,
               "model": named_metrics(oof.age_years, oof.prediction),
               "train_median_dummy": named_metrics(oof.age_years, oof.dummy_prediction),
               "coverage": {"development_images": len(manifest), "unique_predictions": oof.sample_id.nunique(),
                            "fold_counts": {str(k): int(v) for k, v in oof.cv_fold.value_counts().sort_index().items()},
                            "group_fold_overlap": 0},
               "fold_mae_mean": float(np.mean([r["metrics"]["mae"] for r in records])),
               "fold_mae_sample_std": float(np.std([r["metrics"]["mae"] for r in records], ddof=1))}
    write_json(output / "metrics.json", metrics)
    write_json(output / "subgroup-metrics.json", subgroup_metrics(oof))
    write_json(output / "input-runs.json", records)
    write_json(output / "protocol.json", plan)
    write_json(output / "provenance.json", {"created_at": utc_now(), "git": git_state(),
               "environment": environment(), "development_manifest_sha256": plan["development_manifest_sha256"]})
    files = [output / name for name in ("oof_predictions.csv", "fold_metrics.csv", "metrics.json", "subgroup-metrics.json", "input-runs.json", "protocol.json", "provenance.json")]
    if execution:
        write_json(output / "execution-amendment.json", execution)
        files.append(output / "execution-amendment.json")
        for name, original in (("preprocessing-cache-audit.json", execution["pixel_cache"]["audit"]),
                               ("augmentation-equivalence.json", execution["equivalence_proof"]["path"])):
            path = output / name
            path.write_bytes(Path(original).read_bytes())
            files.append(path)
    write_json(output / "checksums.json", {path.name: file_hash(path) for path in files})
    return output


def publish_aggregate(plan, output, execution=None):
    output = Path(output)
    if (output / "result.json").exists():
        raise ValueError("Aggregate already published; refusing to create a duplicate run")
    checksums = json.loads((output / "checksums.json").read_text())
    for name, digest in checksums.items():
        if file_hash(output / name) != digest:
            raise ValueError("Aggregate changed before publication")
    records = json.loads((output / "input-runs.json").read_text())
    metrics = json.loads((output / "metrics.json").read_text())
    baseline = verify_protocol(plan, execution)
    config = {"tracking": baseline["tracking"], "scope": metrics["scope"], "protocol": plan,
              "input_run_ids": [record["run_id"] for record in records], "execution_amendment": execution}
    directory = Path(plan["output"]) / "summary-run"
    with start_run(config, directory, "cv-summary", plan["name"]) as run:
        for record in records:
            run.use_artifact(record["artifact"], type="model")
        run.summary.update({f"oof/{key}": value for key, value in metrics["model"].items() if value is not None})
        run.summary.update({"holdout_evaluated": False, "development_images": metrics["coverage"]["development_images"],
                            "completed_folds": 5, "dummy_oof_mae": metrics["train_median_dummy"]["mae"]})
        artifact = log_files(run, plan["name"], "cross-validation",
                             [output / name for name in [*checksums, "checksums.json"]],
                             metadata={"scope": metrics["scope"], "manifest_sha256": plan["development_manifest_sha256"]})
        artifact.wait()
        write_json(output / "result.json", {"status": "complete", "scope": metrics["scope"], "run_id": run.id,
                   "wandb_url": run.url, "artifact": artifact.qualified_name, "holdout_evaluated": False})
    return json.loads((output / "result.json").read_text())
