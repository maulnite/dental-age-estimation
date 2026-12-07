"""Single-seed study contracts and validation shared by jobs and controller."""
import copy
import json
from pathlib import Path

import numpy as np
import pandas as pd

from .backbones import REGISTRY, DIAGNOSTIC_MODELS
from .cross_validation import named_metrics, validate_predictions, _same_metrics
from .data import load_config
from .provenance import environment, file_hash, utc_now, write_json


def atomic_json(path, value):
    path = Path(path)
    temporary = path.with_name(path.name + ".tmp")
    write_json(temporary, value)
    temporary.replace(path)


def verify_study(path, check_sources=True):
    study = load_config(path)
    policy = load_config(study["policy"])
    for name, expected in ((study["policy"], study["policy_sha256"]),
                           (policy["base_config"], policy["base_config_sha256"]),
                           (study["weights"], study["weights_sha256"]),
                           (study["preflight"], study["preflight_sha256"]),
                           (policy["data"]["manifest"], policy["data"]["manifest_sha256"])):
        if file_hash(name) != expected:
            raise ValueError(f"Frozen study input changed: {name}")
    random = policy["randomness"]
    if study["seed"] != 20260903 or random["initial_training_seeds"] != [study["seed"]] or random["maximum_initial_training_seeds"] != 1:
        raise ValueError("Only the single initial training seed 20260903 is permitted")
    if study["models"] != list(REGISTRY) or set(study["models"]) != set(policy["backbone_comparison"]["planned_members"]):
        raise ValueError("Study must include all six registered models")
    if study["diagnostics"] != list(DIAGNOSTIC_MODELS) or study["folds"] != list(range(5)):
        raise ValueError("Diagnostic/fold coverage changed")
    if study["holdout_evaluated"] or study["concurrent_training_processes"] != 1:
        raise ValueError("Development-only sequential execution is required")
    preflight = json.loads(Path(study["preflight"]).read_text())
    if not all(preflight.get(key) for key in ("all_passed", "remote_restore_sha256_match",
                                              "baseline_initial_state_bitwise_equal", "baseline_cpu_rng_equal", "baseline_epoch_loop_ast_equal")):
        raise ValueError("Pretrained runtime/baseline parity preflight has not passed")
    if preflight["weights_sha256"] != study["weights_sha256"] or preflight["training_seed"] != study["seed"] or preflight["policy_sha256"] != study["policy_sha256"]:
        raise ValueError("Preflight weights, policy, or training seed differ")
    if environment()["packages"] != preflight["environment"]["packages"]:
        raise ValueError("Runtime packages changed after the pretrained preflight")
    if check_sources:
        for name, digest in study["source_sha256"].items():
            if file_hash(name) != digest:
                raise ValueError(f"Frozen scientific/runner source changed: {name}")
    cache = study["pixel_cache"]
    if file_hash(cache["audit"]) != cache["audit_sha256"]:
        raise ValueError("Pinned resize cache audit changed")
    output = Path(study["output"]).resolve()
    if not output.is_relative_to(Path.cwd().resolve() / "runs"):
        raise ValueError("Study output must remain inside this project's runs directory")
    return study, policy


def resolved_config(study_path, model_id, family, fold):
    study, policy = verify_study(study_path)
    if model_id not in study["models"] or fold not in study["folds"]:
        raise ValueError("Unregistered model or validation fold")
    if family not in {"native", "diagnostic"} or family == "diagnostic" and (fold != 0 or model_id not in study["diagnostics"]):
        raise ValueError("Invalid diagnostic coverage")
    config = copy.deepcopy(load_config(policy["base_config"]))
    config.update(name=f"backbone-{family}-{model_id}", seed=study["seed"], validation_fold=fold,
                  reference="07A-07A.1-07B", deviation="Harmonized single-seed protocol; historical recipes remain separate.")
    config["model"] = {"id": model_id, "family": family, "weights_manifest": study["weights"],
                       "attention_precision": REGISTRY[model_id].get("attention_precision", "native baseline AMP")}
    config["execution"] = {"pixel_cache": study["pixel_cache"]}
    config["research"] = {"policy_id": policy["id"], "policy_sha256": study["policy_sha256"],
                          "study": study["name"], "study_config": str(study_path),
                          "study_sha256": file_hash(study_path), "family": family,
                          "weights_sha256": study["weights_sha256"], "source_sha256": study["source_sha256"]}
    config["tracking"]["group"] = study["name"]
    return config


def checked_payload(directory, expected_scope=None):
    directory = Path(directory)
    result = json.loads((directory / "result.json").read_text())
    if result["status"] != "complete" or result["holdout_evaluated"] or not result.get("artifact"):
        raise ValueError("Job is not a completed development-only cloud-backed result")
    if expected_scope and result["scope"] != expected_scope:
        raise ValueError("Job evaluation scope differs")
    checksums = json.loads((directory / "checksums.json").read_text())
    if not checksums:
        raise ValueError("Empty job checksum manifest")
    for name, expected in checksums.items():
        path = (directory / name).resolve()
        if not path.is_relative_to(directory.resolve()) or not path.is_file() or file_hash(path) != expected:
            raise ValueError(f"Saved job checksum failed: {name}")
    return result, checksums


def validate_native_or_diagnostic(directory, config, manifest):
    scope = "backbone-native-development" if config["model"]["family"] == "native" else "backbone-head-diagnostic"
    result, checksums = checked_payload(directory, scope)
    directory = Path(directory)
    expected_config = {**config, "scope": scope}
    if json.loads((directory / "config.json").read_text()) != expected_config:
        raise ValueError("Completed job differs from its frozen resolved config")
    required = {"best.pt", "last.pt", "config.json", "provenance.json", "history.csv",
                "validation_predictions.csv", "best-metrics.json", "subgroup-metrics.json", "dummy-validation.json"}
    if not required.issubset(checksums):
        raise ValueError("Incomplete scientific model bundle")
    provenance = json.loads((directory / "provenance.json").read_text())
    if provenance["git"]["dirty"] or provenance["source_sha256"] != config["research"]["source_sha256"]:
        raise ValueError("Uncommitted or changed scientific sources")
    if provenance["manifest_sha256"] != file_hash(Path(config["data"]["prepared_dir"]) / "development.csv"):
        raise ValueError("Job development manifest identity differs")
    fold = config["validation_fold"]
    predictions = validate_predictions(pd.read_csv(directory / "validation_predictions.csv"), fold, manifest)
    from .metrics import regression_metrics
    actual = regression_metrics(predictions.age_years, predictions.prediction)
    if not _same_metrics(actual, result["best_metrics"]) or not _same_metrics(actual, json.loads((directory / "best-metrics.json").read_text())):
        raise ValueError("Saved metrics do not match numeric predictions")
    dummy = regression_metrics(predictions.age_years, predictions.dummy_prediction)
    if not _same_metrics(dummy, json.loads((directory / "dummy-validation.json").read_text())):
        raise ValueError("Dummy baseline did not use training-only labels")
    history = pd.read_csv(directory / "history.csv")
    if history.epoch.tolist() != list(range(1, result["epochs"] + 1)) or (history.optimizer_steps <= 0).any():
        raise ValueError("Incomplete epochs or no real optimizer updates")
    best, bad, selected = float("inf"), 0, None
    for row in history.itertuples():
        if bad >= config["training"]["patience"]:
            raise ValueError("Training continued after the frozen stopping rule")
        if row.val_mae < best - 1e-4:
            best, selected, bad = row.val_mae, row.epoch, 0
        else:
            bad += 1
    if selected != result["best_epoch"] or not np.isclose(best, actual["mae"], rtol=1e-8, atol=1e-9):
        raise ValueError("Checkpoint selection differs from history")
    if result["epochs"] > config["training"]["epochs"] or (result["epochs"] < config["training"]["epochs"] and bad < config["training"]["patience"]):
        raise ValueError("Job ended outside the fixed epoch/early-stopping budget")
    record = {"fold": fold, "directory": str(directory), "run_id": provenance["run_id"],
              "wandb_url": result["wandb_url"], "artifact": result["artifact"], "git": provenance["git"],
              "train_n": len(manifest) - len(predictions), "validation_n": len(predictions),
              "best_epoch": selected, "completed_epochs": result["epochs"], "checksums": checksums,
              "measured_epoch_seconds": float(history.seconds.sum()),
              "metrics": named_metrics(predictions.age_years, predictions.prediction)}
    predictions["run_id"] = provenance["run_id"]
    return record, predictions


def jobs(study):
    reference = "efficientnet_b0_imagenet"
    result = [(f"native-{reference}-f{f}", "native", reference, f) for f in study["folds"]]
    result.append((f"probe-{reference}", "probe", reference, 0))
    for model in study["models"]:
        if model == reference:
            continue
        result.append((f"probe-{model}", "probe", model, 0))
        result.extend((f"native-{model}-f{fold}", "native", model, fold) for fold in study["folds"])
    result += [(f"diagnostic-{m}-f0", "diagnostic", m, 0) for m in study["diagnostics"]]
    return result
