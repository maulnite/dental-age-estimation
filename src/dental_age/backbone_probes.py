"""Frozen-feature ridge probes with preprocessing fitted inside grouped inner CV."""
import json
import copy
from importlib.metadata import version
from pathlib import Path
import shutil
import time
import uuid

import joblib
import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.model_selection import GridSearchCV, StratifiedGroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
import torch
from torch.utils.data import DataLoader

from .backbones import REGISTRY, build_backbone, weight_record
from .backbone_study import atomic_json, verify_study
from .cross_validation import named_metrics
from .data import load_config, load_development
from .metrics import subgroup_metrics
from .pixel_cache import PixelCache
from .provenance import environment, file_hash, git_state, utc_now, write_json
from .tracking import log_files, start_run
from .training import DentalDataset, transforms, seed_everything, seed_worker


def fit_probe(features, labels, groups, strata, seed):
    splitter = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=seed)
    splits = list(splitter.split(features, strata, groups))
    for train, validation in splits:
        if set(np.asarray(groups)[train]) & set(np.asarray(groups)[validation]):
            raise ValueError("Probe inner-CV group leakage")
    # Scaler belongs inside GridSearchCV's estimator, so inner validation never fits it.
    search = GridSearchCV(make_pipeline(StandardScaler(), Ridge()),
                          {"ridge__alpha": [0.01, 0.1, 1., 10., 100., 1000.]},
                          scoring="neg_mean_absolute_error", cv=splits, n_jobs=1,
                          refit=True, error_score="raise", return_train_score=False)
    search.fit(features, labels)
    return search, splits


def persist_probe_predictions(frame, prediction, path):
    from .cross_validation import _same_metrics
    saved = frame.copy()
    # Pandas emits a shorter decimal for float32 columns; float64 preserves
    # the exact original float32 value when the CSV is parsed as float64.
    saved["prediction"] = np.asarray(prediction, dtype=np.float64)
    metrics = named_metrics(saved.age_years, saved.prediction)
    saved.to_csv(path, index=False)
    restored = pd.read_csv(path)
    if not _same_metrics(named_metrics(restored.age_years, restored.prediction), metrics):
        raise ValueError("Probe prediction CSV round-trip changes numeric metrics")
    return saved, metrics


def run_probe(study_path, model_id, directory):
    study, policy = verify_study(study_path)
    if model_id not in study["models"]:
        raise ValueError("Unknown probe model")
    if model_id in study.get("probe_serialization_recovery", {}):
        return recover_probe_serialization(study_path, model_id, directory)
    seed_everything(study["seed"], True)
    torch.set_num_threads(policy["resources"]["cpu_threads"])
    torch.cuda.set_per_process_memory_fraction(policy["resources"]["gpu_memory_fraction"])
    baseline = load_config(policy["base_config"])
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=False)
    run_id = uuid.uuid4().hex[:8]
    config = {"scope": "backbone-frozen-probe", "seed": study["seed"], "model_id": model_id,
              "validation_fold": 0, "policy_id": policy["id"], "policy_sha256": study["policy_sha256"],
              "study_sha256": file_hash(study_path), "weights_sha256": study["weights_sha256"],
              "tracking": {**baseline["tracking"], "group": study["name"]},
              "probe": "StandardScaler+Ridge; grouped inner CV; negative MAE selection",
              "prediction_serialization": "float64 conversion before CSV; preserve exact float32 model values",
              "feature_precision": "float32-no-autocast", "random_augmentation": False}
    write_json(directory / "config.json", config)
    provenance = {"created_at": utc_now(), "run_id": run_id, "git": git_state(), "environment": environment(),
                  "probe_packages": {name: version(name) for name in ("scipy", "joblib")},
                  "source_sha256": study["source_sha256"], "scope": config["scope"],
                  "manifest_sha256": policy["data"]["manifest_sha256"],
                  "pretrained": weight_record(model_id, study["weights"])}
    write_json(directory / "provenance.json", provenance)
    with start_run(config, directory, "linear-probe", f"probe-{model_id}", run_id=run_id) as run:
        write_json(directory / "wandb-run.json", {"id": run.id, "url": run.url})
        frame, root, _ = load_development(baseline["data"]["prepared_dir"])
        cache = PixelCache(study["pixel_cache"], frame, baseline["image"])
        run.use_artifact(study["pixel_cache"]["artifact"], type="data-provenance")
        dataset = DentalDataset(frame, root, transforms(baseline["image"], False), cache=cache)
        loader = DataLoader(dataset, batch_size=baseline["training"]["batch_size"], shuffle=False,
                            num_workers=2, worker_init_fn=seed_worker, pin_memory=True,
                            generator=torch.Generator().manual_seed(study["seed"]))
        model = build_backbone(model_id, study["weights"], feature_only=True).cuda().eval()
        features = np.lib.format.open_memmap(directory / "features.npy", mode="w+", dtype=np.float32,
                                             shape=(len(frame), REGISTRY[model_id]["features"]))
        offset, started = 0, time.monotonic()
        with torch.inference_mode():
            for batch in loader:
                vectors = model(batch["image"].cuda()).float().cpu().numpy()
                end = offset + len(vectors)
                if vectors.shape != (len(batch["sample_id"]), features.shape[1]) or not np.isfinite(vectors).all():
                    raise ValueError("Invalid native pooled feature output")
                if list(batch["sample_id"]) != frame.sample_id.iloc[offset:end].tolist():
                    raise ValueError("Feature order differs from the frozen manifest")
                features[offset:end] = vectors
                offset = end
                atomic_json(directory / "feature-progress.json", {"images": offset, "total": len(frame), "updated_at": utc_now()})
        if offset != len(frame):
            raise ValueError("Incomplete feature extraction")
        features.flush()
        del model
        torch.cuda.empty_cache()
        train = frame.cv_fold.to_numpy() != 0
        inner_groups = frame.loc[train, "group_id"].to_numpy()
        inner_strata = (frame.loc[train, "source"].astype(str) + "|" + frame.loc[train, "age_bin"].astype(str)).to_numpy()
        search, splits = fit_probe(np.asarray(features[train]), frame.loc[train, "age_years"].to_numpy(),
                                   inner_groups, inner_strata, study["seed"])
        prediction = search.predict(np.asarray(features[~train])).astype(np.float64)
        validation = frame.loc[~train, ["sample_id", "source", "age_years", "age_bin", "cv_fold"]].copy()
        validation, metrics = persist_probe_predictions(validation, prediction, directory / "validation_predictions.csv")
        write_json(directory / "best-metrics.json", metrics)
        write_json(directory / "subgroup-metrics.json", subgroup_metrics(validation))
        joblib.dump(search.best_estimator_, directory / "probe.joblib")
        pd.DataFrame(search.cv_results_).drop(columns="params").to_csv(directory / "inner-search.csv", index=False)
        feature_record = {"sha256": file_hash(directory / "features.npy"), "shape": list(features.shape),
                          "dtype": "float32", "manifest_sha256": policy["data"]["manifest_sha256"],
                          "frozen_features_local_only": True, "alpha": float(search.best_params_["ridge__alpha"]),
                          "inner_fold_counts": [{"train": len(t), "validation": len(v), "group_overlap": 0} for t, v in splits],
                          "measured_seconds": time.monotonic() - started}
        write_json(directory / "feature-provenance.json", feature_record)
        run.summary.update({**{f"validation/{k}": v for k, v in metrics.items() if v is not None},
                            "alpha": feature_record["alpha"], "holdout_evaluated": False,
                            "feature_dimensions": features.shape[1], "inner_group_overlap": 0})
        names = ["config.json", "provenance.json", "validation_predictions.csv", "best-metrics.json",
                 "subgroup-metrics.json", "probe.joblib", "inner-search.csv", "feature-provenance.json"]
        write_json(directory / "checksums.json", {name: file_hash(directory / name) for name in names})
        artifact = log_files(run, f"backbone-probe-{model_id}-{run_id}", "backbone-probe",
                             [directory / name for name in [*names, "checksums.json"]], metadata={"scope": config["scope"]})
        artifact.wait()
        result = {"status": "complete", "scope": config["scope"], "run_id": run_id, "metrics": metrics,
                  "artifact": artifact.qualified_name, "wandb_url": run.url, "holdout_evaluated": False}
    atomic_json(directory / "result.json", result)
    print(json.dumps(result), flush=True)


def recover_probe_serialization(study_path, model_id, directory):
    """Republish exact existing predictions with full CSV precision; never refit."""
    from .backbone_study import checked_payload
    from .cross_validation import _same_metrics
    study, policy = verify_study(study_path)
    recovery = study["probe_serialization_recovery"][model_id]
    source = Path(recovery["directory"])
    previous, _ = checked_payload(source, "backbone-frozen-probe")
    archived = load_config(recovery["original_study"])
    if (previous["run_id"] != recovery["run_id"] or previous["artifact"] != recovery["artifact"] or
            file_hash(source / "checksums.json") != recovery["checksums_sha256"] or
            file_hash(source / "features.npy") != recovery["features_sha256"] or
            file_hash(recovery["original_study"]) != recovery["original_study_sha256"]):
        raise ValueError("Original probe recovery identity/checksums differ")
    original_config = json.loads((source / "config.json").read_text())
    provenance = json.loads((source / "provenance.json").read_text())
    if (original_config["seed"] != study["seed"] or original_config["model_id"] != model_id or
            original_config["study_sha256"] != recovery["original_study_sha256"] or
            original_config["weights_sha256"] != study["weights_sha256"] or
            provenance["source_sha256"] != archived["source_sha256"] or provenance["git"]["dirty"] or
            provenance["environment"]["packages"] != environment()["packages"]):
        raise ValueError("Original probe scientific provenance differs")
    frame, _, _ = load_development(load_config(policy["base_config"])["data"]["prepared_dir"], verify_images=False)
    features = np.load(source / "features.npy", mmap_mode="r")
    estimator = joblib.load(source / "probe.joblib")
    mask = frame.cv_fold.to_numpy() == 0
    prediction = estimator.predict(np.asarray(features[mask]))
    legacy = pd.read_csv(source / "validation_predictions.csv")
    if not np.array_equal(prediction, legacy.prediction.to_numpy().astype(np.float32)):
        raise ValueError("Recovery does not exactly reproduce original float32 predictions")
    prediction = prediction.astype(np.float64)
    metrics = named_metrics(frame.loc[mask, "age_years"], prediction)
    if not _same_metrics(metrics, previous["metrics"]):
        raise ValueError("Recovered predictions changed original probe metrics")
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=False)
    run_id = uuid.uuid4().hex[:8]
    config = copy.deepcopy(original_config)
    config.update(study_sha256=file_hash(study_path), recovery=recovery,
                  prediction_serialization="float64 conversion before CSV; exact original float32 predictions")
    provenance.update(created_at=utc_now(), run_id=run_id, git=git_state(), environment=environment(),
                      source_sha256=study["source_sha256"], recovery={**recovery, "model_refit": False, "gpu_work": False})
    write_json(directory / "config.json", config)
    write_json(directory / "provenance.json", provenance)
    for name in ("probe.joblib", "inner-search.csv", "features.npy", "feature-provenance.json"):
        shutil.copyfile(source / name, directory / name)
    validation = frame.loc[mask, ["sample_id", "source", "age_years", "age_bin", "cv_fold"]].copy()
    validation, persisted_metrics = persist_probe_predictions(validation, prediction, directory / "validation_predictions.csv")
    if not _same_metrics(persisted_metrics, metrics):
        raise ValueError("Corrected CSV changes recovered probe metrics")
    write_json(directory / "best-metrics.json", metrics)
    write_json(directory / "subgroup-metrics.json", subgroup_metrics(validation))
    with start_run(config, directory, "linear-probe-recovery", f"probe-{model_id}-serialization-recovery", run_id=run_id) as run:
        write_json(directory / "wandb-run.json", {"id": run.id, "url": run.url})
        run.use_artifact(previous["artifact"], type="backbone-probe")
        run.summary.update({**{f"validation/{k}": v for k, v in metrics.items() if v is not None},
                            "recovered_without_refitting": True, "holdout_evaluated": False})
        names = ["config.json", "provenance.json", "validation_predictions.csv", "best-metrics.json",
                 "subgroup-metrics.json", "probe.joblib", "inner-search.csv", "feature-provenance.json"]
        write_json(directory / "checksums.json", {name: file_hash(directory / name) for name in names})
        artifact = log_files(run, f"backbone-probe-{model_id}-{run_id}", "backbone-probe",
                             [directory / n for n in [*names, "checksums.json"]], metadata={"scope": config["scope"]})
        artifact.wait()
        result = {"status": "complete", "scope": config["scope"], "run_id": run_id, "metrics": metrics,
                  "artifact": artifact.qualified_name, "wandb_url": run.url, "holdout_evaluated": False}
    atomic_json(directory / "result.json", result)
    print(json.dumps(result), flush=True)


def validate_probe(directory, study_path, model_id, manifest):
    from .backbone_study import checked_payload
    from .cross_validation import validate_predictions, _same_metrics
    study, _ = verify_study(study_path)
    directory = Path(directory)
    result, _ = checked_payload(directory, "backbone-frozen-probe")
    config = json.loads((directory / "config.json").read_text())
    provenance = json.loads((directory / "provenance.json").read_text())
    if config["seed"] != study["seed"] or config["model_id"] != model_id or config["study_sha256"] != file_hash(study_path):
        raise ValueError("Probe identity or single-seed configuration differs")
    if provenance["git"]["dirty"] or provenance["source_sha256"] != study["source_sha256"]:
        raise ValueError("Probe scientific source provenance differs")
    prediction = validate_predictions(pd.read_csv(directory / "validation_predictions.csv"), 0, manifest)
    if not _same_metrics(named_metrics(prediction.age_years, prediction.prediction), result["metrics"]):
        raise ValueError("Probe metrics differ from numeric validation outputs")
    feature_record = json.loads((directory / "feature-provenance.json").read_text())
    if file_hash(directory / "features.npy") != feature_record["sha256"]:
        raise ValueError("Local frozen feature cache changed")
    return result
