"""08E: matched single/dual-view five-fold continuation with immutable fold-0 reuse."""
import json
from pathlib import Path

import numpy as np
import pandas as pd

from .backbone_reporting import paired_group_bootstrap
from .backbone_study import checked_payload
from .cross_validation import _same_metrics, combine_predictions, named_metrics, validate_predictions
from .data import load_config
from .fixed_ensemble import load_inputs as load_global_inputs, verify_spec as verify_global
from .metrics import regression_metrics, subgroup_metrics
from .provenance import environment, file_hash, git_state, utc_now, write_json
from .representation_study import (SCOPE as SCREEN_SCOPE, variant_config,
    validate_representation, verify_spec as verify_representation)
from .three_model_ensemble import checked_restore
from .tracking import log_files, start_run

SCOPE = "representation-fivefold-development"
OOF_SCOPE = "validation-selected-development-oof"
SUMMARY_SCOPE = "matched-representation-fivefold-development"
VARIANTS = ["letterbox_320", "dualview_320"]
STRETCH, LETTER, DUAL, GLOBAL = "stretch_256", "letterbox_320", "dualview_320", "global_convnext_50_50"
SD_BLEND, GD_BLEND, GATE = "fixed_stretch_dual_50_50", "fixed_global_dual_50_50", "historical_fixed_sigmoid"
METHODS = [STRETCH, LETTER, DUAL, GLOBAL, SD_BLEND, GD_BLEND, GATE]
COMPARISONS = [(DUAL, LETTER), (DUAL, STRETCH), (LETTER, STRETCH), (SD_BLEND, STRETCH),
    (SD_BLEND, DUAL), (GD_BLEND, GLOBAL), (GD_BLEND, DUAL), (GATE, GLOBAL), (GATE, GD_BLEND)]
PRIMARY = COMPARISONS[0]


def verify_cv(path, require_reuse=True):
    spec = load_config(path)
    parent, _ = verify_representation(spec["parent_representation"])
    global_spec, _ = verify_global(spec["parent_global"])
    for key in ["parent_representation", "parent_global", "representation_verification", "gating_verification", "historical_reference"]:
        if file_hash(spec[key]) != spec[key+"_sha256"]:
            raise ValueError("Frozen 08E parent evidence changed")
    expected = {"name": "stage08e-representation-fivefold-v1", "output": "runs/stage08e-representation-fivefold-v1",
        "seed": 20260903, "variants": VARIANTS, "folds": list(range(5)), "new_training_folds": [1, 2, 3, 4],
        "new_training_jobs": 8, "concurrent_training_processes": 1, "job_order": "fold_then_variant",
        "training": parent["training"], "changed_factors": ["second_view_and_fusion_architecture"],
        "methods": METHODS, "primary_comparison": list(PRIMARY), "planned_comparisons": [list(p) for p in COMPARISONS],
        "sigmoid_reference": {"threshold": 45., "temperature": 2., "maximum_dual_weight": 1., "logit_clip": [-30., 30.]},
        "fit_fusion_parameters": False, "holdout_evaluated": False, "bootstrap_draws": 1000,
        "bootstrap_scope": "conditional_group_resampling_overall_mae_without_refitting",
        "minimum_free_gpu_mib": 12288, "prepared_dir": "data/processed/legacy-v2"}
    if any(spec[k] != v for k, v in expected.items()) or spec["manifest_sha256"] != parent["manifest_sha256"] or spec["manifest_sha256"] != global_spec["manifest_sha256"]:
        raise ValueError("Only the frozen matched 08E single-seed eight-job continuation is permitted")
    for key in ["representation_verification", "gating_verification"]:
        if not json.loads(Path(spec[key]).read_text())["all_passed"]:
            raise ValueError("Parent study is not independently verified")
    for name, digest in spec["source_sha256"].items():
        if file_hash(name) != digest:
            raise ValueError(f"Frozen 08E source changed: {name}")
    for variant in VARIANTS:
        pin = spec["fold0"][variant]
        result, _ = checked_payload(pin["directory"], SCREEN_SCOPE)
        if (result["run_id"] != pin["run_id"] or result["artifact"] != pin["artifact"]
                or file_hash(Path(pin["directory"])/"checksums.json") != pin["checksums_sha256"]):
            raise ValueError("Frozen representation fold-0 identity changed")
    if require_reuse:
        pin = spec["reuse_verification"]
        if not pin or file_hash(pin["path"]) != pin["sha256"]:
            raise ValueError("08E reuse audit is missing or changed")
        proof = json.loads(Path(pin["path"]).read_text())
        if (not proof["all_passed"] or proof["source_sha256"] != spec["source_sha256"]
                or proof["parent_representation_sha256"] != spec["parent_representation_sha256"]
                or proof["environment"]["packages"] != environment()["packages"]):
            raise ValueError("08E reuse source/runtime verification differs")
    return spec, parent, global_spec


def cv_config(path, variant, fold, require_reuse=True):
    spec, _, _ = verify_cv(path, require_reuse)
    if variant not in VARIANTS or fold not in range(5):
        raise ValueError("Unregistered representation/fold")
    config = variant_config(spec["parent_representation"], variant)
    if fold == 0:
        return config
    config.update(name=f"stage08e-{variant}", validation_fold=fold,
        reference="08E-harmonized-matched-representation-fivefold",
        deviation="Continue frozen 08C scientific recipe on development folds 1-4; matched single/dual controls.")
    config["research"].update(family="representation-fivefold", study=spec["name"], study_config=str(path),
        study_sha256=file_hash(path), source_sha256={**config["research"]["source_sha256"], **spec["source_sha256"]},
        changed_factors=spec["changed_factors"], control=spec["fold0"][variant],
        control_role="same_recipe_fold0_lineage_not_fold_matched_validation_control")
    config["tracking"]["group"] = spec["name"]
    return config


def scientific_recipe(config):
    return {key: config[key] for key in ["seed", "data", "image", "model", "training", "representation"]}


def cv_jobs(spec):
    return [(f"{variant}-f{fold}", variant, fold) for fold in spec["folds"] for variant in spec["variants"]]


def fixed_predictions(stretch, imagenet, letter, dual):
    arrays = [np.asarray(x, dtype=np.float64) for x in [stretch, imagenet, letter, dual]]
    if (arrays[0].ndim != 1 or not len(arrays[0]) or any(x.shape != arrays[0].shape for x in arrays)
            or not np.isfinite(arrays).all()):
        raise ValueError("Fixed fusion requires four finite aligned prediction vectors")
    stretch, imagenet, letter, dual = arrays
    global_prediction = .5*stretch+.5*imagenet
    proxy = .5*(global_prediction+dual)
    weight = 1/(1+np.exp(-np.clip((proxy-45.)/2., -30, 30)))
    return {STRETCH: stretch, LETTER: letter, DUAL: dual, GLOBAL: global_prediction,
        SD_BLEND: .5*stretch+.5*dual, GD_BLEND: .5*global_prediction+.5*dual,
        GATE: (1-weight)*global_prediction+weight*dual}, weight


def analyze(manifest, predictions):
    if list(predictions) != METHODS or any(len(x) != len(manifest) for x in predictions.values()):
        raise ValueError("Incomplete 08E methods/population")
    y = manifest.age_years.to_numpy(dtype=float)
    metrics, folds, subgroups = {}, [], []
    for name, values in predictions.items():
        metrics[name] = named_metrics(y, values)
        metrics[name]["composite"] = .5*(metrics[name]["mae"]+metrics[name]["macro_mae"])
        for fold in range(5):
            mask = manifest.cv_fold.to_numpy() == fold
            folds.append({"method": name, "fold": fold, **named_metrics(y[mask], values[mask])})
        for column in ["source", "age_bin"]:
            for value in manifest[column].drop_duplicates():
                mask = manifest[column].to_numpy() == value
                subgroups.append({"method": name, "group": column, "value": str(value), **named_metrics(y[mask], values[mask])})
    comparisons, residual, absolute = paired_group_bootstrap(manifest, predictions, 20260903, 1000)
    lookup = {(r["candidate"], r["reference"]): r for r in comparisons}
    comparisons = [{**lookup[p], "role": "primary" if p == PRIMARY else "secondary", "multiplicity_adjusted": False} for p in COMPARISONS]
    return {"metrics": metrics, "folds": folds, "subgroups": subgroups, "comparisons": comparisons,
        "residual": residual, "absolute": absolute}


def publish(path, directory, names, name, scope, inputs, summary):
    spec, _, _ = verify_cv(path)
    directory = Path(directory)
    config = {"scope": scope, "seed": spec["seed"], "spec": spec,
        "tracking": {**load_config("configs/baseline.yaml")["tracking"], "group": spec["name"]}}
    write_json(directory/"config.json", config)
    write_json(directory/"provenance.json", {"created_at": utc_now(), "git": git_state(), "environment": environment(),
        "source_sha256": spec["source_sha256"], "spec_sha256": file_hash(path), "manifest_sha256": spec["manifest_sha256"]})
    names = list(names)+["config.json", "provenance.json"]
    write_json(directory/"checksums.json", {n: file_hash(directory/n) for n in names})
    with start_run(config, directory, "cross-validation", name) as run:
        for artifact, kind in inputs:
            run.use_artifact(artifact, type=kind)
        run.summary.update({**summary, "holdout_evaluated": False})
        artifact = log_files(run, name, "cross-validation", [directory/n for n in names+["checksums.json"]], metadata={"scope": scope})
        artifact.wait()
        result = {"status": "complete", "scope": scope, "run_id": run.id, "wandb_url": run.url,
            "artifact": artifact.qualified_name, "holdout_evaluated": False}
    write_json(directory/"result.json", result)
    return result


def model_oof(path, variant, records, parts, manifest):
    spec, _, _ = verify_cv(path)
    if variant not in VARIANTS or sorted(r["fold"] for r in records) != list(range(5)):
        raise ValueError("Five complete registered folds required")
    oof = combine_predictions(parts, manifest)
    directory = Path(spec["output"])/"aggregates"/variant
    directory.mkdir(parents=True, exist_ok=False)
    oof.to_csv(directory/"oof_predictions.csv", index=False)
    metrics = named_metrics(oof.age_years, oof.prediction)
    write_json(directory/"metrics.json", {"model": metrics, "variant": variant,
        "development_images": len(oof), "scope": OOF_SCOPE, "holdout_evaluated": False})
    write_json(directory/"input-runs.json", records)
    write_json(directory/"subgroup-metrics.json", subgroup_metrics(oof))
    pd.DataFrame([{**{k: r[k] for k in ["fold", "run_id", "best_epoch", "completed_epochs", "optimizer_updates", "amp_skips", "measured_epoch_seconds"]},
        **r["metrics"]} for r in records]).to_csv(directory/"fold_metrics.csv", index=False)
    return publish(path, directory, ["oof_predictions.csv", "metrics.json", "input-runs.json", "subgroup-metrics.json", "fold_metrics.csv"],
        f"{spec['name']}-{variant}-oof", OOF_SCOPE, [(r["artifact"], "model") for r in records],
        {f"oof/{k}": v for k, v in metrics.items() if v is not None})


def study_summary(path, results):
    spec, _, global_spec = verify_cv(path)
    manifest, bases, global_records = load_global_inputs(global_spec)
    arrays = {}
    for variant in VARIANTS:
        directory = Path(results[variant]["directory"])
        checked_restore(directory, {**results[variant], "checksums_sha256": file_hash(directory/"checksums.json")}, OOF_SCOPE)
        frame = pd.read_csv(directory/"oof_predictions.csv")
        aligned = combine_predictions([frame.loc[frame.cv_fold == fold] for fold in range(5)], manifest)
        arrays[variant] = aligned.prediction.to_numpy(dtype=float)
    predictions, weight = fixed_predictions(bases["convnext_tiny_dinov3"], bases["convnext_tiny_imagenet"], arrays[LETTER], arrays[DUAL])
    analysis = analyze(manifest, predictions)
    directory = Path(spec["output"])/"aggregate"
    directory.mkdir(exist_ok=False)
    frame = manifest[["sample_id", "age_years", "source", "age_bin", "group_id", "cv_fold"]].copy()
    for name, values in predictions.items():
        frame[f"prediction_{name}"] = values
    frame["historical_sigmoid_dual_weight"] = weight
    frame.to_csv(directory/"oof_predictions.csv", index=False)
    write_json(directory/"metrics.json", analysis["metrics"])
    write_json(directory/"input-results.json", {"new_oof": results, "global_oof": global_records})
    for key, filename in [("folds", "fold_metrics.csv"), ("subgroups", "subgroup_metrics.csv"), ("comparisons", "paired-bootstrap.csv")]:
        pd.DataFrame(analysis[key]).to_csv(directory/filename, index=False)
    analysis["residual"].to_csv(directory/"residual-correlation.csv")
    analysis["absolute"].to_csv(directory/"absolute-error-correlation.csv")
    lines = ["# Stage 08E matched representation five-fold development OOF", "",
        "1,727 development images; seed 20260903; two reused folds and eight new jobs.",
        "Primary: dual-view-320 minus matched single-view letterbox-320. All fusion parameters are fixed.", "",
        "| Method | OOF MAE | RMSE | Macro MAE | 45+ macro MAE |", "| :-- | --: | --: | --: | --: |"]
    for name, row in analysis["metrics"].items():
        lines.append(f"| {name} | {row['mae']:.4f} | {row['rmse']:.4f} | {row['macro_mae']:.4f} | {row['tail_45plus_macro_mae']:.4f} |")
    lines += ["", "Historical fixed gate: threshold 45, temperature 2, maximum dual fraction 1, prediction-mean proxy.",
        "It is a predeclared historical reference, not a gate selected/refitted from the new OOF labels.",
        "Validation-selected development estimates after fold-0 screening, not a fresh independent confirmatory test.",
        "Group-bootstrap intervals condition on fitted predictions and omit training/selection/seed uncertainty.",
        "Secondary comparisons are unadjusted. No learned fusion, specialist or additional seed starts automatically.", ""]
    (directory/"report.md").write_text("\n".join(lines))
    inputs = [(r["artifact"], "cross-validation") for r in [*results.values(), *global_records.values()]]
    return publish(path, directory, ["oof_predictions.csv", "metrics.json", "input-results.json", "fold_metrics.csv", "subgroup_metrics.csv",
        "paired-bootstrap.csv", "residual-correlation.csv", "absolute-error-correlation.csv", "report.md"], spec["name"], SUMMARY_SCOPE, inputs,
        {f"{name}/{key}": value for name, row in analysis["metrics"].items() for key, value in row.items() if value is not None})


def validate_fold(directory, config, manifest):
    """Validate any frozen fold using the unchanged low-LR trainer's output contract."""
    directory = Path(directory)
    scope = SCREEN_SCOPE if config["validation_fold"] == 0 else SCOPE
    result, checksums = checked_payload(directory, scope)
    required = {"best.pt", "last.pt", "config.json", "provenance.json", "history.csv",
                "validation_predictions.csv", "best-metrics.json", "subgroup-metrics.json",
                "dummy-validation.json", "optimizer-specification.json"}
    if not required.issubset(checksums):
        raise ValueError("Incomplete CV scientific bundle")
    if json.loads((directory / "config.json").read_text()) != {**config, "scope": scope}:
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
    if fold:
        control = Path(config["research"]["control"]["directory"])
        original = json.loads((control/"provenance.json").read_text())
        if (provenance["model_parameters"] != original["model_parameters"]
                or json.loads((directory/"optimizer-specification.json").read_text()) != json.loads((control/"optimizer-specification.json").read_text())):
            raise ValueError("CV model dimensions or optimizer parameter groups differ from the same-variant fold-0 recipe")
    predictions = validate_predictions(pd.read_csv(directory / "validation_predictions.csv"), fold, manifest)
    metrics = regression_metrics(predictions.age_years, predictions.prediction)
    if not _same_metrics(metrics, result["best_metrics"]) or not _same_metrics(metrics, json.loads((directory / "best-metrics.json").read_text())):
        raise ValueError("CV metrics do not match numeric predictions")
    if not _same_metrics(regression_metrics(predictions.age_years, predictions.dummy_prediction), json.loads((directory / "dummy-validation.json").read_text())):
        raise ValueError("Incorrect training-only CV dummy")
    saved_subgroups = json.loads((directory/"subgroup-metrics.json").read_text())
    if len(saved_subgroups) != predictions.source.nunique()+predictions.age_bin.nunique():
        raise ValueError("Incomplete fold subgroup table")
    for row in saved_subgroups:
        mask = predictions[row["group"]].to_numpy() == row["value"]
        if not _same_metrics(regression_metrics(predictions.loc[mask, "age_years"], predictions.loc[mask, "prediction"]),
                {k: v for k, v in row.items() if k not in {"group", "value"}}):
            raise ValueError("CV fold subgroup metrics differ from predictions")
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
    return {"variant": config["representation"]["variant"], "fold": fold, "model_id": config["model"]["id"], "run_id": result["run_id"],
            "artifact": result["artifact"], "wandb_url": result["wandb_url"], "directory": str(directory),
            "git": provenance["git"], "train_n": len(train), "validation_n": len(predictions),
            "best_epoch": selected, "completed_epochs": result["epochs"],
            "optimizer_updates": int(history.optimizer_steps.sum()), "amp_skips": int(history.amp_skipped_steps.sum()),
            "measured_epoch_seconds": float(history.seconds.sum()),
            "prediction_std": float(predictions.prediction.to_numpy(dtype=np.float64).std()),
            "minimum_epoch_prediction_std": float(history.val_prediction_std.min()),
            "metrics": named_metrics(predictions.age_years, predictions.prediction)}, predictions
