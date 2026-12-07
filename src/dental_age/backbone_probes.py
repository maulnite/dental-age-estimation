"""Frozen-feature ridge probes with preprocessing fitted inside grouped inner CV."""
import json
from importlib.metadata import version
from pathlib import Path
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


def run_probe(study_path, model_id, directory):
    study, policy = verify_study(study_path)
    if model_id not in study["models"]:
        raise ValueError("Unknown probe model")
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
        prediction = search.predict(np.asarray(features[~train]))
        validation = frame.loc[~train, ["sample_id", "source", "age_years", "age_bin", "cv_fold"]].copy()
        validation["prediction"] = prediction
        metrics = named_metrics(validation.age_years, prediction)
        validation.to_csv(directory / "validation_predictions.csv", index=False)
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
