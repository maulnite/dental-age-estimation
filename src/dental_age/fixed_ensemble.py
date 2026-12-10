"""Stage 08A fixed blend and descriptive complementarity; no learned parameters."""
import json
from pathlib import Path

import numpy as np
import pandas as pd

from .backbone_reporting import paired_group_bootstrap
from .backbone_study import checked_payload
from .convnext_lr_cv import verify_cv
from .cross_validation import _same_metrics, combine_predictions, named_metrics
from .data import load_config, load_development
from .provenance import environment, file_hash

MODELS = ["convnext_tiny_dinov3", "convnext_tiny_imagenet"]
BLEND = "fixed_50_50"
SCOPE = "development-oof-fixed-ensemble"


def fixed_blend(first, second):
    """The only deployable ensemble formula in this family; labels are not inputs."""
    first, second = np.asarray(first, dtype=np.float64), np.asarray(second, dtype=np.float64)
    if first.ndim != 1 or first.shape != second.shape or not len(first):
        raise ValueError("Expected two equal nonempty prediction vectors")
    if not np.isfinite(first).all() or not np.isfinite(second).all():
        raise ValueError("Nonfinite base predictions")
    return .5 * first + .5 * second


def align_oof(frame, manifest):
    """Reject membership/label/group drift and return the frozen manifest order."""
    if "group_id" not in frame or frame.sample_id.duplicated().any():
        raise ValueError("Missing OOF groups or duplicate IDs")
    if len(frame) != len(manifest) or set(frame.sample_id) != set(manifest.sample_id):
        raise ValueError("OOF membership differs from development")
    aligned = frame.set_index("sample_id").loc[manifest.sample_id]
    if not np.array_equal(aligned.group_id.astype(str).to_numpy(), manifest.group_id.astype(str).to_numpy()):
        raise ValueError("OOF group identities changed")
    return combine_predictions([frame.loc[frame.cv_fold == fold] for fold in range(5)], manifest)


def verify_spec(path):
    spec = load_config(path)
    parent, _, _ = verify_cv(spec["parent_cv"])
    if (file_hash(spec["parent_cv"]) != spec["parent_cv_sha256"]
            or file_hash(spec["parent_verification"]) != spec["parent_verification_sha256"]
            or file_hash(spec["historical_reference"]) != spec["historical_reference_sha256"]):
        raise ValueError("Frozen parent CV evidence changed")
    if (spec["models"] != MODELS or spec["weights"] != [.5, .5] or spec["seed"] != 20260903
            or spec["bootstrap_draws"] != 1000 or spec["primary_reference"] != MODELS[0]
            or spec["holdout_evaluated"] or spec["fit_parameters"] or spec["new_training_jobs"] != 0
            or spec["cpu_threads"] != 4):
        raise ValueError("Only the frozen 50/50 two-model analysis is authorized")
    if not Path(spec["output"]).resolve().is_relative_to(Path.cwd().resolve() / "runs"):
        raise ValueError("Analysis output must remain inside project runs/")
    for model in MODELS:
        if Path(spec["inputs"][model]["directory"]).resolve() != (Path(parent["output"]) / "aggregates" / model).resolve():
            raise ValueError("Only the two completed low-LR OOF inputs are permitted")
    for name, digest in spec["source_sha256"].items():
        if file_hash(name) != digest:
            raise ValueError(f"Frozen ensemble source changed: {name}")
    return spec, parent


def load_inputs(spec):
    manifest, _, audit = load_development(spec["prepared_dir"], verify_images=False)
    manifest_sha = file_hash(Path(spec["prepared_dir"]) / "development.csv")
    if manifest_sha != spec["manifest_sha256"] or len(manifest) != 1727:
        raise ValueError("Stage 08A development cohort changed")
    predictions, records = {}, {}
    for model in spec["models"]:
        pinned = spec["inputs"][model]
        directory = Path(pinned["directory"])
        result, checksums = checked_payload(directory, "validation-selected-development-oof")
        if (result["run_id"] != pinned["run_id"] or result["artifact"] != pinned["artifact"]
                or file_hash(directory / "checksums.json") != pinned["checksums_sha256"]
                or file_hash(directory / "oof_predictions.csv") != pinned["oof_sha256"]):
            raise ValueError("Pinned OOF artifact identity changed")
        config = json.loads((directory / "config.json").read_text())
        provenance = json.loads((directory / "provenance.json").read_text())
        if (config["model"]["id"] != model or config["seed"] != spec["seed"]
                or config["research"]["study_sha256"] != spec["parent_cv_sha256"]
                or config["validation_folds"] != list(range(5))
                or provenance["git"]["dirty"] or provenance["manifest_sha256"] != manifest_sha
                or provenance["environment"]["packages"] != environment()["packages"]):
            raise ValueError("OOF recipe, scope, provenance or environment differs")
        aligned = align_oof(pd.read_csv(directory / "oof_predictions.csv"), manifest)
        metrics = named_metrics(aligned.age_years, aligned.prediction)
        stored = json.loads((directory / "metrics.json").read_text())
        if not _same_metrics(metrics, stored["model"]) or stored["coverage"]["development_images"] != len(manifest):
            raise ValueError("Base OOF metrics do not match predictions")
        restored = Path("artifacts/restored") / result["run_id"]
        proof = json.loads((restored / "RESTORE_VERIFICATION.json").read_text())
        if not proof["all_sha256_match"] or proof["artifact"] != result["artifact"]:
            raise ValueError("OOF restore proof differs")
        if json.loads((restored / "checksums.json").read_text()) != checksums:
            raise ValueError("Restored OOF checksum manifest differs")
        for name, digest in checksums.items():
            path = (restored / name).resolve()
            if not path.is_relative_to(restored.resolve()) or file_hash(path) != digest:
                raise ValueError("Restored OOF payload changed")
        predictions[model] = aligned.prediction.to_numpy(dtype=np.float64)
        records[model] = {**pinned, "metrics": metrics, "coverage": stored["coverage"],
                          "restored_payloads": len(checksums), "restore_all_sha256_match": True,
                          "git": provenance["git"]}
    return manifest, predictions, records


def disagreement_bins(values):
    """Quantile bins keep identical disagreements together; ties can reduce bin count."""
    values = pd.Series(values, dtype=np.float64)
    if not len(values) or not np.isfinite(values).all():
        raise ValueError("Disagreement bins require finite values")
    if values.nunique() == 1:
        return np.zeros(len(values), dtype=int)
    return pd.qcut(values, q=4, labels=False, duplicates="drop").to_numpy(dtype=int)


def safe_correlation(first, second, method="pearson"):
    first, second = np.asarray(first, dtype=np.float64), np.asarray(second, dtype=np.float64)
    if len(first) < 2 or first.std() == 0 or second.std() == 0:
        return None
    return float(pd.Series(first).corr(pd.Series(second), method=method))


def analyze(manifest, base_predictions, seed=20260903, draws=1000):
    first, second = (np.asarray(base_predictions[model], dtype=np.float64) for model in MODELS)
    blend = fixed_blend(first, second)
    y = manifest.age_years.to_numpy(dtype=np.float64)
    if len(blend) != len(y):
        raise ValueError("Prediction and development lengths differ")
    predictions = {MODELS[0]: first, MODELS[1]: second, BLEND: blend}
    metrics = {name: named_metrics(y, values) for name, values in predictions.items()}
    errors = {name: values - y for name, values in predictions.items()}
    ae_first, ae_second = np.abs(errors[MODELS[0]]), np.abs(errors[MODELS[1]])
    disagreement = np.abs(first - second)
    # Label-informed diagnostic only. Never inserted into deployable predictions/leaderboard.
    oracle = np.where(ae_first <= ae_second, first, second)
    oracle_metrics = named_metrics(y, oracle)
    oracle_summary = {"deployable": False, "scope": "label-informed-diagnostic-only",
                      "tie_rule": "choose_dinov3", "metrics": oracle_metrics,
                      "mae_headroom_vs_dinov3": metrics[MODELS[0]]["mae"] - oracle_metrics["mae"],
                      "fixed_blend_minus_oracle_mae": metrics[BLEND]["mae"] - oracle_metrics["mae"],
                      "lower_bound_scope": "hard_selection_between_base_predictions_only_not_all_weighted_blends"}
    complementarity = {"residual_pearson": safe_correlation(errors[MODELS[0]], errors[MODELS[1]]),
                       "residual_spearman": safe_correlation(errors[MODELS[0]], errors[MODELS[1]], "spearman"),
                       "absolute_error_pearson": safe_correlation(ae_first, ae_second),
                       "dinov3_win_fraction": float((ae_first < ae_second).mean()),
                       "imagenet_win_fraction": float((ae_second < ae_first).mean()),
                       "exact_tie_fraction": float((ae_first == ae_second).mean()),
                       "opposite_residual_sign_fraction": float((errors[MODELS[0]] * errors[MODELS[1]] < 0).mean()),
                       "blend_beats_both_fraction": float((np.abs(blend-y) < np.minimum(ae_first, ae_second)).mean()),
                       "mean_prediction_disagreement": float(disagreement.mean()),
                       "p90_prediction_disagreement": float(np.quantile(disagreement, .90)),
                       "cancellation_gain_vs_average_base_mae": .5 * (metrics[MODELS[0]]["mae"] + metrics[MODELS[1]]["mae"]) - metrics[BLEND]["mae"]}
    bootstrap, residual, absolute = paired_group_bootstrap(manifest, predictions, seed, draws)
    bootstrap = [row for row in bootstrap if row["candidate"] == BLEND]
    folds, subgroups, quartiles = [], [], []
    for name, values in predictions.items():
        for fold in range(5):
            select = manifest.cv_fold.to_numpy() == fold
            folds.append({"method": name, "fold": fold, **named_metrics(y[select], values[select])})
        for column in ("source", "age_bin"):
            for value in manifest[column].drop_duplicates():
                select = manifest[column].to_numpy() == value
                subgroups.append({"method": name, "group": column, "value": str(value), **named_metrics(y[select], values[select])})
    bins = disagreement_bins(disagreement)
    for index in sorted(np.unique(bins)):
        select = bins == index
        values = {name: float(np.abs(prediction[select] - y[select]).mean()) for name, prediction in predictions.items()}
        quartiles.append({"quartile": f"Q{index+1}", "n": int(select.sum()),
                          "mean_disagreement": float(disagreement[select].mean()),
                          "minimum_disagreement": float(disagreement[select].min()),
                          "maximum_disagreement": float(disagreement[select].max()),
                          **{f"mae_{name}": value for name, value in values.items()},
                          "blend_minus_dinov3_mae": values[BLEND] - values[MODELS[0]],
                          "blend_minus_imagenet_mae": values[BLEND] - values[MODELS[1]]})
    frame = manifest[["sample_id", "age_years", "source", "age_bin", "group_id", "cv_fold"]].copy()
    for name, prediction in predictions.items():
        frame[f"prediction_{name}"] = prediction
    return {"predictions": frame, "metrics": metrics, "oracle": oracle_summary,
            "complementarity": complementarity, "bootstrap": bootstrap, "folds": folds,
            "subgroups": subgroups, "disagreement_quartiles": quartiles,
            "residual_correlation": residual, "absolute_error_correlation": absolute}
