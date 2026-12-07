"""Complete model OOF bundles and an aggregate-only study report."""
import json
from pathlib import Path

import numpy as np
import pandas as pd

from .backbone_study import atomic_json, checked_payload, verify_study
from .cross_validation import combine_predictions, named_metrics, _same_metrics
from .data import load_config
from .metrics import subgroup_metrics
from .provenance import environment, file_hash, git_state, utc_now, write_json
from .tracking import log_files, start_run


def paired_group_bootstrap(frame, predictions, seed, draws=1000):
    """Conditional error resampling over near-duplicate groups, not training seeds."""
    keys = list(predictions)
    residual = np.column_stack([np.asarray(predictions[key]) - frame.age_years.to_numpy() for key in keys])
    if not np.isfinite(residual).all():
        raise ValueError("Non-finite comparison predictions")
    errors = np.abs(residual)
    _, group = np.unique(frame.group_id.astype(str), return_inverse=True)
    counts = np.bincount(group)
    sums = np.column_stack([np.bincount(group, weights=errors[:, i]) for i in range(len(keys))])
    selection = np.random.default_rng(seed).integers(0, len(counts), size=(draws, len(counts)))
    boot = sums[selection].sum(axis=1) / counts[selection].sum(axis=1)[:, None]
    rows = []
    for i, candidate in enumerate(keys):
        for j in range(i):
            low, high = np.quantile(boot[:, i] - boot[:, j], [0.025, 0.975])
            rows.append({"candidate": candidate, "reference": keys[j],
                         "mae_difference": float(errors[:, i].mean() - errors[:, j].mean()),
                         "conditional_ci95_low": float(low), "conditional_ci95_high": float(high),
                         "resampled_groups": len(counts), "bootstrap_draws": draws})
    return rows, pd.DataFrame(residual, columns=keys).corr(), pd.DataFrame(errors, columns=keys).corr()


def publish_bundle(study_path, directory, names, name, kind, scope, summary, inputs, extra=None):
    study, policy = verify_study(study_path)
    directory = Path(directory)
    names = list(names)
    write_json(directory / "provenance.json", {"created_at": utc_now(), "git": git_state(),
               "environment": environment(), "policy_id": policy["id"], "policy_sha256": study["policy_sha256"],
               "study_sha256": file_hash(study_path), "source_sha256": study["source_sha256"],
               "development_manifest_sha256": policy["data"]["manifest_sha256"]})
    names.append("provenance.json")
    write_json(directory / "checksums.json", {n: file_hash(directory / n) for n in names})
    tracking = load_config(policy["base_config"])["tracking"]
    config = {"tracking": {**tracking, "group": study["name"]}, "scope": scope,
              "seed": study["seed"], "policy_id": policy["id"], "policy_sha256": study["policy_sha256"],
              "study_sha256": file_hash(study_path), **(extra or {})}
    with start_run(config, directory, kind, name) as run:
        for artifact, artifact_type in inputs:
            run.use_artifact(artifact, type=artifact_type)
        run.summary.update({**summary, "holdout_evaluated": False})
        artifact = log_files(run, name, kind, [directory / n for n in [*names, "checksums.json"]], metadata={"scope": scope})
        artifact.wait()
        result = {"status": "complete", "scope": scope, "run_id": run.id,
                  "artifact": artifact.qualified_name, "wandb_url": run.url, "holdout_evaluated": False}
    atomic_json(directory / "result.json", result)
    return result


def model_oof(study_path, model_id, records, parts, manifest):
    study, _ = verify_study(study_path)
    directory = Path(study["output"]) / "aggregates" / model_id
    if (directory / "result.json").exists():
        result, _ = checked_payload(directory, "validation-selected-development-oof")
        predictions = pd.read_csv(directory / "oof_predictions.csv")
        combined = combine_predictions(parts, manifest)
        validated = combine_predictions([predictions.loc[predictions.cv_fold == f] for f in range(5)], manifest)
        if not np.allclose(combined.prediction.to_numpy(), validated.prediction.to_numpy(), rtol=0, atol=1e-10):
            raise ValueError("Existing OOF differs from independently validated folds")
        metrics = json.loads((directory / "metrics.json").read_text())
        if not _same_metrics(named_metrics(validated.age_years, validated.prediction), metrics["model"]):
            raise ValueError("Existing OOF metrics differ from numeric predictions")
        return result
    directory.mkdir(parents=True, exist_ok=False)
    oof = combine_predictions(parts, manifest)
    oof.to_csv(directory / "oof_predictions.csv", index=False)
    metrics = {"scope": "validation-selected-development-oof", "model_id": model_id,
               "seed": study["seed"], "holdout_evaluated": False,
               "model": named_metrics(oof.age_years, oof.prediction),
               "train_median_dummy": named_metrics(oof.age_years, oof.dummy_prediction),
               "coverage": {"development_images": len(oof), "unique_predictions": oof.sample_id.nunique(), "group_fold_overlap": 0},
               "fold_mae_mean": float(np.mean([r["metrics"]["mae"] for r in records])),
               "fold_mae_sample_std": float(np.std([r["metrics"]["mae"] for r in records], ddof=1))}
    write_json(directory / "metrics.json", metrics)
    write_json(directory / "subgroup-metrics.json", subgroup_metrics(oof))
    write_json(directory / "input-runs.json", records)
    pd.DataFrame([{**{k: r[k] for k in ("fold", "run_id", "best_epoch", "completed_epochs", "measured_epoch_seconds")}, **r["metrics"]} for r in records]).to_csv(directory / "fold_metrics.csv", index=False)
    write_json(directory / "study.json", study)
    return publish_bundle(study_path, directory,
            ["oof_predictions.csv", "metrics.json", "subgroup-metrics.json", "input-runs.json", "fold_metrics.csv", "study.json"],
            f"{study['name']}-{model_id}-oof", "cross-validation", metrics["scope"],
            {**{f"oof/{k}": v for k, v in metrics["model"].items() if v is not None}, "completed_folds": 5},
            [(r["artifact"], "model") for r in records], {"model_id": model_id})


def write_comparison_outputs(directory, study, model_results, probe_results, diagnostic_records, native_records):
    """Use only completed per-family results; never take a best-of-family score."""
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=False)
    rows, probe_rows, diagnostic_rows, screen_rows = [], [], [], []
    predictions = {}
    comparison_frame = None
    for model_id in study["models"]:
        source = Path(model_results[model_id]["directory"])
        metrics = json.loads((source / "metrics.json").read_text())
        oof = pd.read_csv(source / "oof_predictions.csv")
        if comparison_frame is None:
            comparison_frame = oof[["sample_id", "age_years", "source", "age_bin", "group_id", "cv_fold"]].copy()
        elif not oof[["sample_id", "age_years", "source", "age_bin", "group_id", "cv_fold"]].equals(comparison_frame):
            raise ValueError("Compared models do not have the same OOF row order/labels")
        predictions[model_id] = oof.prediction.to_numpy()
        records = native_records[model_id]
        rows.append({"model_id": model_id, "seed": study["seed"], **metrics["model"],
                     "fold_mae_sample_std": metrics["fold_mae_sample_std"],
                     "completed_epochs": sum(r["completed_epochs"] for r in records),
                     "measured_epoch_seconds": sum(r["measured_epoch_seconds"] for r in records),
                     "wandb_url": model_results[model_id]["wandb_url"]})
        probe_rows.append({"model_id": model_id, "seed": study["seed"], **probe_results[model_id]["metrics"],
                           "wandb_url": probe_results[model_id]["wandb_url"]})
        screen_rows.append({"model_id": model_id, "seed": study["seed"], "fold": 0, **records[0]["metrics"]})
    for model_id, record in diagnostic_records.items():
        control = native_records[model_id][0]["metrics"]
        diagnostic_rows.append({"model_id": model_id, "seed": study["seed"], "fold": 0,
                                **record["metrics"], "native_control_mae": control["mae"],
                                "mae_difference_vs_native": record["metrics"]["mae"] - control["mae"],
                                "wandb_url": record["wandb_url"]})
    tables = {"native-oof": rows, "frozen-probes": probe_rows, "head-diagnostics": diagnostic_rows, "fold0-screening": screen_rows}
    for name, data in tables.items():
        pd.DataFrame(data).to_csv(directory / f"{name}.csv", index=False)
    comparisons, residual_correlation, error_correlation = paired_group_bootstrap(comparison_frame, predictions, study["seed"])
    pd.DataFrame(comparisons).to_csv(directory / "paired-error-bootstrap.csv", index=False)
    residual_correlation.to_csv(directory / "residual-correlation.csv", index_label="model_id")
    error_correlation.to_csv(directory / "absolute-error-correlation.csv", index_label="model_id")
    comparison_frame.assign(**{f"prediction_{k}": v for k, v in predictions.items()}).to_csv(directory / "combined_oof_predictions.csv", index=False)
    write_json(directory / "study.json", study)
    write_json(directory / "input-results.json", {"native": model_results, "probes": probe_results, "diagnostics": diagnostic_records})
    report = ["# Six-model single-seed backbone study", "", f"Training seed: {study['seed']}. Historical holdout excluded.", "",
              "## Primary native-head five-fold OOF", "", "| Model | MAE | RMSE | R² |", "| :-- | --: | --: | --: |"]
    for row in sorted(rows, key=lambda x: x["mae"]):
        report.append(f"| {row['model_id']} | {row['mae']:.4f} | {row['rmse']:.4f} | {row['r2']:.4f} |")
    report += ["", "The frozen probes and four head/target diagnostics use only fold 0 and are separate comparisons.",
               "Fold-0 screening reuses primary CV jobs. No second-seed runs or best-of-family substitutions are used.",
               "All OOF scores are validation-selected development estimates; fold variation is not training-seed robustness.", ""]
    (directory / "report.md").write_text("\n".join(report))
    return [f"{name}.csv" for name in tables] + ["paired-error-bootstrap.csv", "residual-correlation.csv",
             "absolute-error-correlation.csv", "combined_oof_predictions.csv"]


def study_summary(study_path, model_results, probe_results, diagnostic_records, native_records):
    study, _ = verify_study(study_path)
    directory = Path(study["output"]) / "aggregate"
    if (directory / "result.json").exists():
        return checked_payload(directory, "single-seed-backbone-study")[0]
    names = write_comparison_outputs(directory, study, model_results, probe_results, diagnostic_records, native_records)
    files = names + ["study.json", "input-results.json", "report.md"]
    inputs = [(r["artifact"], "cross-validation") for r in model_results.values()]
    inputs += [(r["artifact"], "backbone-probe") for r in probe_results.values()]
    inputs += [(r["artifact"], "model") for r in diagnostic_records.values()]
    return publish_bundle(study_path, directory, files, study["name"], "backbone-study", "single-seed-backbone-study",
                          {"models": 6, "native_folds": 30, "probes": 6, "diagnostics": 4, "training_seed_count": 1}, inputs)
