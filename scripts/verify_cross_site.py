"""Independent source membership, epoch selection, target metrics and grouped CIs."""
import argparse
from datetime import datetime
import hashlib
import json
import math
import os
from pathlib import Path
import subprocess
import sys

os.environ["CUDA_VISIBLE_DEVICES"] = ""
for key in ["OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"]: os.environ[key] = "4"
sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"src"))
import numpy as np
import pandas as pd
import torch
from verify_crossfitted_ensemble import compare_metrics, independent_metrics, same
from dental_age.cross_site import METADATA, SCOPE, SUMMARY, resolved_config, verify_spec
from dental_age.provenance import environment, file_hash, utc_now, write_json
from dental_age.three_model_ensemble import checked_restore
from dental_age.tracking import configure_storage

PAIRS = [("fkg_to_iium", "fkg_ub", "iium"), ("iium_to_fkg", "iium", "fkg_ub")]
BINS = ["0–10", "10–18", "18–30", "30–45", "45–60", "60+"]


def independent_intervals(frame, prediction, median):
    y = frame.age_years.to_numpy(float)
    model_error, prior_error = np.abs(prediction-y), np.abs(median-y)
    names = sorted(frame.group_id.astype(str).unique())
    positions = [np.flatnonzero(frame.group_id.astype(str).to_numpy() == g) for g in names]
    sampled = np.random.default_rng(20260903).integers(0, len(names), size=(1000, len(names)))
    observed = [b for b in BINS if frame.age_bin.eq(b).any()]
    # Direct per-draw row replication, rather than production's group sufficient statistics.
    maes, macros, absolute_maes, absolute_macros = [], [], [], []
    labels = frame.age_bin.to_numpy()
    for selected in sampled:
        index = np.concatenate([positions[j] for j in selected])
        difference = (model_error-prior_error)[index]
        maes.append(difference.mean())
        absolute_maes.append(model_error[index].mean())
        masks = [labels[index] == b for b in observed]
        if all(m.any() for m in masks):
            macros.append(np.mean([difference[m].mean() for m in masks]))
            absolute_macros.append(np.mean([model_error[index][m].mean() for m in masks]))
    assert len(macros) >= 950
    result = []
    for metric, delta, absolute in [("macro_mae", macros, absolute_macros), ("mae", maes, absolute_maes)]:
        point = (np.mean([(model_error-prior_error)[labels == b].mean() for b in observed]) if metric == "macro_mae" else (model_error-prior_error).mean())
        low, high = np.quantile(delta, [.025, .975])
        ml, mh = np.quantile(absolute, [.025, .975])
        result.append({"metric": metric, "difference_vs_source_median": float(point), "conditional_ci95_low": float(low),
            "conditional_ci95_high": float(high), "model_ci95_low": float(ml), "model_ci95_high": float(mh),
            "bootstrap_draws": 1000, "valid_draws": len(delta), "resampled_groups": len(names), "observed_age_bins": len(observed),
            "role": "co_primary_direction" if metric == "macro_mae" else "secondary", "multiplicity_adjusted": False})
    return result


def restore(path, scope, pin=None):
    path = Path(path)
    result = json.loads((path/"result.json").read_text())
    return checked_restore(path, pin or {**result, "checksums_sha256": file_hash(path/"checksums.json")}, scope)


def source_proof(provenance, spec):
    assert not provenance["git"]["dirty"] and provenance["environment"]["packages"] == environment()["packages"]
    for path, digest in spec["source_sha256"].items():
        assert provenance["source_sha256"][path] == digest
        assert hashlib.sha256(subprocess.check_output(["git", "show", f"{provenance['git']['commit']}:{path}"])).hexdigest() == digest


def valid_frame(frame, reference):
    assert len(frame) == len(reference) and frame.sample_id.is_unique
    for key in METADATA: assert np.array_equal(frame[key], reference[key]), key
    assert np.isfinite(frame.prediction).all()


def independent_partition_audit(parts):
    train, source_val, target = parts
    standardization = {"mean": float(train.age_years.mean()), "std": float(train.age_years.std(ddof=1))}
    common = [b for b in BINS if all(part.age_bin.eq(b).any() for part in parts)]
    audit = {"source": str(train.source.iloc[0]), "target": str(target.source.iloc[0]),
        "source_training_standardization": standardization, "source_training_median": float(train.age_years.median()),
        "common_observed_age_bins": common, "partitions": {}}
    for role, part in zip(["train", "source_validation", "target"], parts):
        audit["partitions"][role] = {"n": len(part), "groups": int(part.group_id.nunique()),
            "membership_sha256": hashlib.sha256(part[METADATA].to_csv(index=False).encode()).hexdigest(),
            "minimum_age": float(part.age_years.min()), "maximum_age": float(part.age_years.max()),
            "age_bins": {b: int(part.age_bin.eq(b).sum()) for b in BINS},
            "outside_source_training_age_range": int(((part.age_years < train.age_years.min())|(part.age_years > train.age_years.max())).sum())}
    return audit


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--spec", default="configs/cross-site-screen.yaml")
    parser.add_argument("--output", default="artifacts/cross-site-verification.json")
    args = parser.parse_args()
    output = Path(args.output)
    if output.exists() or not output.resolve().is_relative_to(Path.cwd().resolve()): raise SystemExit("Use a new project-local proof path")
    torch.set_num_threads(4)
    spec, template = verify_spec(args.spec)
    batch = Path(spec["output"])
    assert json.loads((batch/"status.json").read_text())["status"] in {"independent-verification", "complete"}
    frame = pd.read_csv(Path(template["data"]["prepared_dir"])/"development.csv")
    assert frame.role.eq("development").all() and not frame.outer_fold.eq(0).any() and len(frame) == 1727
    _, preflight_record = restore(spec["preflight"]["directory"], "source-only-cross-site-preflight", spec["preflight"])
    preflight = json.loads(Path(spec["preflight"]["path"]).read_text())
    records, metrics, audits, intervals, selections = [preflight_record], {}, {}, [], {}
    total_epochs, total_updates, total_skips = 0, 0, 0
    for direction, source, target_site in PAIRS:
        directory = batch/"jobs"/direction
        result, record = restore(directory, SCOPE)
        assert record["restored_payloads"] == 15
        records.append(record)
        config = json.loads((directory/"config.json").read_text())
        assert config == resolved_config(args.spec, direction)
        provenance = json.loads((directory/"provenance.json").read_text())
        source_proof(provenance, spec)
        train = frame.loc[(frame.source == source)&(frame.cv_fold != 0)].copy()
        val = frame.loc[(frame.source == source)&(frame.cv_fold == 0)].copy()
        target = frame.loc[(frame.source == target_site)&(frame.cv_fold == 0)].copy()
        for a, b in [(train, val), (train, target), (val, target)]: assert not set(a.group_id)&set(b.group_id)
        audit = independent_partition_audit((train, val, target))
        assert audit == json.loads((directory/"split-audit.json").read_text()) == preflight["split_audit"][direction]
        audits[direction] = audit
        assert provenance["target_standardization"] == audit["source_training_standardization"]
        assert provenance["source_training_median"] == audit["source_training_median"]
        assert provenance["initialization"] == "original_external_pretrained_weights"
        assert provenance["initialization_backbone_sha256"] == preflight["initialization_backbone_sha256"][direction]
        assert provenance["manifest_sha256"] == spec["manifest_sha256"] and provenance["seed"] == 20260903 and provenance["validation_fold"] == 0
        assert provenance["source_train_n"] == len(train) and provenance["source_validation_n"] == len(val)
        assert provenance["pretrained"]["sha256"] == json.loads(Path(spec["weights_manifest"]).read_text())["models"]["convnext_tiny_dinov3"]["sha256"]
        history = pd.read_csv(directory/"history.csv")
        epochs = pd.read_csv(directory/"source-epoch-predictions.csv")
        assert 1 <= len(history) <= 20 and history.epoch.tolist() == list(range(1, len(history)+1))
        assert len(epochs) == len(history)*len(val)
        best, best_epoch, bad = float("inf"), None, 0
        for row in history.to_dict("records"):
            assert bad < 5
            epoch = int(row["epoch"])
            part = epochs.loc[epochs.epoch == epoch]
            valid_frame(part, val)
            actual = independent_metrics(part.age_years.to_numpy(), part.prediction.to_numpy())
            compare_metrics(actual, {k: row[k] if pd.notna(row[k]) else None for k in
                ["mae", "rmse", "r2", "bias", "macro_mae", "prediction_std", "n", "within_1y", "within_2y", "within_5y", "tail_45plus_macro_mae", "historical_tail_30plus_macro_mae"]})
            if actual["mae"] < best-1e-4: best, best_epoch, bad = actual["mae"], epoch, 0
            else: bad += 1
            same(row["selection_score"], actual["mae"])
            assert row["optimizer_updates"] > 0 and row["optimizer_updates"]+row["amp_skips"] == math.ceil(len(train)/16)
            assert np.isfinite(row["train_loss"]) and row["seconds"] > 0
            same([row["backbone_lr"], row["head_lr"]], [1e-6+(lr-1e-6)*(1+np.cos(np.pi*epoch/20))/2 for lr in [3e-5, 2e-4]])
        assert len(history) == 20 or bad == 5
        selection = json.loads((directory/"selection.json").read_text())
        assert selection == result["selection"] and selection["best_epoch"] == best_epoch and selection["completed_epochs"] == len(history)
        assert selection["bad_epochs"] == bad and not selection["target_scored_during_selection"]
        assert selection["criterion"] == "source_validation_mae" and selection["best_sha256"] == file_hash(directory/"best.pt")
        same(selection["source_validation_mae"], best)
        selections[direction] = selection
        source_predictions = pd.read_csv(directory/"source-validation-predictions.csv")
        target_predictions = pd.read_csv(directory/"target-predictions.csv")
        valid_frame(source_predictions, val)
        valid_frame(target_predictions, target)
        same(source_predictions.prediction, epochs.loc[epochs.epoch == best_epoch, "prediction"])
        saved_metrics = json.loads((directory/"metrics.json").read_text())
        for role, reference, prediction in [("source_validation", val, source_predictions), ("target", target, target_predictions)]:
            y = reference.age_years.to_numpy()
            compare_metrics(independent_metrics(y, prediction.prediction.to_numpy()), saved_metrics[role]["model"])
            compare_metrics(independent_metrics(y, np.full(len(y), audit["source_training_median"])), saved_metrics[role]["source_median"])
        support = saved_metrics["common_bin_support"]
        assert support["age_bins"] == audit["common_observed_age_bins"]
        for role, reference, prediction in [("source_validation", val, source_predictions), ("target", target, target_predictions)]:
            mask = reference.age_bin.isin(support["age_bins"]).to_numpy()
            compare_metrics(independent_metrics(reference.loc[mask, "age_years"].to_numpy(), prediction.loc[mask, "prediction"].to_numpy()), support[role])
        assert saved_metrics == result["metrics"]
        metrics[direction] = saved_metrics
        table = pd.read_csv(directory/"subgroups.csv")
        assert len(table) == val.age_bin.nunique()+target.age_bin.nunique()
        for row in table.itertuples():
            reference, predicted = (val, source_predictions) if row.role == "source_validation" else (target, target_predictions)
            mask = reference.age_bin.to_numpy() == row.age_bin
            error = predicted.loc[mask, "prediction"].to_numpy()-reference.loc[mask, "age_years"].to_numpy()
            assert row.n == mask.sum()
            same([row.model_mae, row.model_bias, row.source_median_mae], [np.abs(error).mean(), error.mean(), np.abs(reference.loc[mask, "age_years"]-audit["source_training_median"]).mean()])
        expected = independent_intervals(target, target_predictions.prediction.to_numpy(), audit["source_training_median"])
        exported = pd.read_csv(directory/"paired-bootstrap.csv").to_dict("records")
        assert len(exported) == 2
        for a, b in zip(exported, expected):
            for key, value in b.items():
                if isinstance(value, (str, int, bool)): assert a[key] == value
                else: same(a[key], value)
        intervals.extend({"direction": direction, **r} for r in expected)
        best_state = torch.load(directory/"best.pt", map_location="cpu")
        last = torch.load(directory/"last.pt", map_location="cpu")
        assert best_state["epoch"] == best_epoch and last["epoch"] == len(history)
        assert best_state["config"] == last["config"] == config and best_state["provenance"] == provenance
        same(best_state["best_score"], best)
        for key, value in audit["source_training_standardization"].items():
            assert best_state["model"]["age_"+key].item() == float(np.float32(value))
        assert all(torch.isfinite(t).all() for t in best_state["model"].values())
        assert {"optimizer", "scheduler", "scaler", "rng_python", "rng_numpy", "rng_torch", "rng_cuda"} <= last.keys()
        optim = json.loads((directory/"optimizer-specification.json").read_text())
        assert len(optim) == 2
        for group, name, lr in zip(optim, ["backbone", "head"], [3e-5, 2e-4]):
            assert group["name"] == name and all(p.startswith(name+".") for p in group["parameters"])
            same([group["initial_lr"], group["weight_decay"]], [lr, 1e-4])
        replay = json.loads((directory/"checkpoint-replay.json").read_text())
        assert replay["all_passed"] and replay["serialized_target_prediction_bitwise_equal"] and replay["target_scored_only_after_selection"]
        assert replay["selected_at"] == selection["selected_at"] and replay["best_sha256_before_and_after_target_inference"] == selection["best_sha256"]
        assert datetime.fromisoformat(replay["target_inference_started_at"]) >= datetime.fromisoformat(selection["selected_at"])
        assert not result["target_used_for_selection"] and not result["holdout_evaluated"]
        total_epochs += len(history)
        total_updates += int(history.optimizer_updates.sum())
        total_skips += int(history.amp_skips.sum())
        del best_state, last
    result, summary_record = restore(batch/"aggregate", SUMMARY)
    records.append(summary_record)
    assert summary_record["restored_payloads"] == 8
    provenance = json.loads((batch/"aggregate"/"provenance.json").read_text())
    source_proof(provenance, spec)
    assert provenance["spec_sha256"] == file_hash(args.spec) and provenance["manifest_sha256"] == spec["manifest_sha256"]
    assert json.loads((batch/"aggregate"/"metrics.json").read_text()) == metrics
    scoreboard = pd.read_csv(batch/"aggregate"/"scoreboard.csv")
    assert len(scoreboard) == 8
    for row in scoreboard.to_dict("records"):
        d, role, method = [row.pop(k) for k in ["direction", "role", "method"]]
        compare_metrics(metrics[d][role][method], {k: None if pd.isna(v) else v for k, v in row.items()})
    pd.testing.assert_frame_equal(pd.read_csv(batch/"aggregate"/"paired-bootstrap.csv"), pd.DataFrame(intervals), check_exact=False, rtol=0, atol=1e-12)
    aggregate_subgroups = pd.read_csv(batch/"aggregate"/"subgroups.csv")
    expected_subgroups = pd.concat([pd.read_csv(batch/"jobs"/d/"subgroups.csv").assign(direction=d) for d, _, _ in PAIRS], ignore_index=True)
    pd.testing.assert_frame_equal(aggregate_subgroups[expected_subgroups.columns], expected_subgroups, check_exact=False, rtol=0, atol=1e-12)
    configure_storage()
    import wandb
    api = wandb.Api(api_key=Path(".secrets/wandb-api-key").read_text().strip(), timeout=30)
    prefix = "orieabyanm-brawijaya-university/orie-dental-age-estimation"
    cloud = {r["run_id"]: api.run(f"{prefix}/{r['run_id']}").state for r in records}
    assert all(v == "finished" for v in cloud.values())
    proof = {"all_passed": True, "verified_at": utc_now(), "scope": SUMMARY, "run_id": result["run_id"], "wandb_url": result["wandb_url"],
        "clean_source_commit": provenance["git"]["commit"], "source_sha256": spec["source_sha256"], "seed": 20260903,
        "manifest_sha256": spec["manifest_sha256"], "split_audit": audits, "source_only_selections": selections,
        "metrics": metrics, "conditional_comparisons": intervals, "independent_epochs_verified": total_epochs,
        "optimizer_updates": total_updates, "amp_skips": total_skips, "restored_payloads": sum(r["restored_payloads"] for r in records),
        "cloud_states": cloud, "source_only_selection_and_training_stats_verified": True, "serialized_target_replay_verified": True,
        "holdout_evaluated": False, "target_used_for_selection": False, "radiographs_uploaded": False, "automatic_full_cv": False}
    write_json(output, proof)
    print(json.dumps(proof, indent=2))


if __name__ == "__main__": main()
