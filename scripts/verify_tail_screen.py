"""Independent epoch metrics, guard decisions, checkpoint tensors and grouped intervals."""
import argparse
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
from dental_age.provenance import environment, file_hash, utc_now, write_json
from dental_age.tail_specialization import ARMS, METADATA, SCOPE, SUMMARY_SCOPE, resolved_config, verify_spec
from dental_age.three_model_ensemble import checked_restore
from dental_age.tracking import configure_storage


def independent_decision(rows, base, guards):
    checks, selected, score = [], 0, float("inf")
    for row in rows:
        finite = all(row.get(k) is not None and np.isfinite(row[k]) for k in
            ["mae", "rmse", "macro_mae", "r2", "prediction_std", "tail_45plus_macro_mae"])
        check = {"finite": bool(finite),
            "mae_ok": bool(finite and row["mae"] <= base["mae"]+guards["max_mae_degradation"]),
            "rmse_ok": bool(finite and row["rmse"] <= base["rmse"]+guards["max_rmse_degradation"]),
            "macro_ok": bool(finite and row["macro_mae"] <= base["macro_mae"]+guards["max_macro_degradation"]),
            "r2_ok": bool(finite and row["r2"] >= base["r2"]-guards["max_r2_degradation"]),
            "pred_std_ok": bool(finite and row["prediction_std"] >= max(guards["minimum_prediction_std"],
                guards["minimum_std_fraction_of_base"]*base["prediction_std"]))}
        value = .25*row["mae"]+.15*row["macro_mae"]+.6*row["tail_45plus_macro_mae"]
        checks.append({**check, "safe": all(check.values()), "selection_score": value})
        if all(check.values()) and value < score-1e-4: selected, score = row["epoch"], value
    candidate = next((row for row in rows if row["epoch"] == selected), None)
    gain = lambda row: base["tail_45plus_macro_mae"]-row["tail_45plus_macro_mae"] >= guards["minimum_tail45_gain"]
    accepted = candidate is not None and gain(candidate)
    return {"candidate_epoch": int(selected), "candidate_available": candidate is not None, "accepted": bool(accepted),
        "safe_epochs": sum(c["safe"] for c in checks),
        "safe_and_tail_qualified_epochs": sum(c["safe"] and gain(r) for c, r in zip(checks, rows)),
        "final_epoch": int(selected) if accepted else 0,
        "reason": "safe_and_tail45_gain" if accepted else ("safe_but_insufficient_tail45_gain" if candidate else "no_safe_candidate")}, checks


def independent_weights(ages, arm):
    index = np.floor(ages).astype(int)
    counts = np.bincount(index, minlength=max(9, int(np.ceil(ages.max()))+2)).astype(float)
    kernel = np.exp(-np.arange(-4, 5)**2/8.)
    frequency = np.convolve(counts, kernel/kernel.sum(), mode="same")[index]
    weights = np.maximum(frequency, 1e-6)**(-.5)
    weights = np.clip(weights/weights.mean(), .25, 5.)
    if arm == "mild_tail": weights *= 1+.6/(1+np.exp(-np.clip((ages-45)/7.5, -30, 30)))
    return np.clip(weights/weights.mean(), .2, 5.5)


def independent_intervals(frame, predictions):
    """Accumulate paired error differences directly, independently of production."""
    y = frame.age_years.to_numpy(float)
    _, group = np.unique(frame.group_id.astype(str), return_inverse=True)
    n = np.bincount(group)
    sampled = np.random.default_rng(20260903).integers(0, len(n), (1000, len(n)))
    tail_bins = [m for m in [(y >= 45)&(y < 60), y >= 60] if m.any()]
    bins_n = [np.bincount(group, weights=m, minlength=len(n)) for m in tail_bins]
    valid = np.logical_and.reduce([c[sampled].sum(axis=1) > 0 for c in bins_n])
    assert valid.sum() >= 950
    rows = []
    for a, b in [("mild_tail", "lds_only"), ("lds_only", "base"), ("mild_tail", "base")]:
        error = np.abs(predictions[a]-y)-np.abs(predictions[b]-y)
        all_delta = np.bincount(group, weights=error)[sampled].sum(axis=1)/n[sampled].sum(axis=1)
        tail_delta = np.mean([np.bincount(group, weights=np.where(mask, error, 0.), minlength=len(n))[sampled].sum(axis=1)[valid]/
            counts[sampled].sum(axis=1)[valid] for mask, counts in zip(tail_bins, bins_n)], axis=0)
        for metric, draws in [("tail_45plus_macro_mae", tail_delta), ("mae", all_delta)]:
            difference = float(np.mean([error[m].mean() for m in tail_bins])) if metric.startswith("tail") else float(error.mean())
            low, high = np.quantile(draws, [.025, .975])
            rows.append({"candidate": a, "reference": b, "metric": metric, "difference": difference,
                "conditional_ci95_low": float(low), "conditional_ci95_high": float(high), "bootstrap_draws": 1000,
                "valid_draws": len(draws), "resampled_groups": len(n), "observed_tail_bins": len(tail_bins),
                "role": "primary" if (a, b, metric) == ("mild_tail", "lds_only", "tail_45plus_macro_mae") else "secondary",
                "multiplicity_adjusted": False})
    return rows


def validate_frame(frame, held):
    assert len(frame) == len(held) and frame.sample_id.is_unique
    for key in METADATA: assert np.array_equal(frame[key], held[key]), key
    assert np.isfinite(frame.prediction).all()


def source_proof(provenance, spec):
    assert not provenance["git"]["dirty"] and provenance["environment"]["packages"] == environment()["packages"]
    for name, digest in spec["source_sha256"].items():
        assert provenance["source_sha256"][name] == digest
        content = subprocess.check_output(["git", "show", f"{provenance['git']['commit']}:{name}"])
        assert hashlib.sha256(content).hexdigest() == digest


def restore(directory, scope, pin=None):
    directory = Path(directory)
    result = json.loads((directory/"result.json").read_text())
    return checked_restore(directory, pin or {**result, "checksums_sha256": file_hash(directory/"checksums.json")}, scope)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--spec", default="configs/tail-screen.yaml")
    parser.add_argument("--output", default="artifacts/tail-screen-verification.json")
    args = parser.parse_args()
    torch.set_num_threads(4)
    output = Path(args.output)
    if output.exists() or not output.resolve().is_relative_to(Path.cwd().resolve()): raise SystemExit("Use a new project-local proof path")
    spec, original = verify_spec(args.spec)
    batch = Path(spec["output"])
    assert json.loads((batch/"status.json").read_text())["status"] in {"independent-verification", "complete"}
    manifest_path = Path(original["data"]["prepared_dir"])/"development.csv"
    assert file_hash(manifest_path) == spec["manifest_sha256"]
    manifest = pd.read_csv(manifest_path)
    train, held = manifest.loc[manifest.cv_fold != 0].copy(), manifest.loc[manifest.cv_fold == 0].copy()
    assert len(manifest) == 1727 and len(held) == 345 and not set(train.group_id)&set(held.group_id)
    standardization = {"mean": float(train.age_years.mean()), "std": float(train.age_years.std(ddof=1))}
    base_dir = Path(spec["base"]["directory"])
    base_result, base_record = restore(base_dir, "representation-fold0-development", spec["base"])
    original_predictions = pd.read_csv(base_dir/"validation_predictions.csv")
    base_values = original_predictions.set_index("sample_id").loc[held.sample_id, "prediction"].to_numpy()
    base_metrics = independent_metrics(held.age_years.to_numpy(), base_values)
    base_state = torch.load(base_dir/"best.pt", map_location="cpu")
    _, audit_record = restore(spec["legacy_audit"]["directory"], "historical-tail-specialization-audit", spec["legacy_audit"])
    _, preflight_record = restore(spec["preflight"]["directory"], "technical-preflight", spec["preflight"])
    records, predictions, decisions, arm_cams = [base_record, audit_record, preflight_record], {"base": base_values}, {}, {}
    for arm in ARMS:
        directory = batch/"jobs"/arm
        result, record = restore(directory, SCOPE)
        records.append(record)
        config = json.loads((directory/"config.json").read_text())
        assert config == resolved_config(args.spec, arm)
        provenance = json.loads((directory/"provenance.json").read_text())
        source_proof(provenance, spec)
        assert provenance["seed"] == 20260903 and provenance["validation_fold"] == 0
        assert provenance["optimizer_reset"] and provenance["scaler_reset"] == 65536.
        assert provenance["manifest_sha256"] == spec["manifest_sha256"] and provenance["target_standardization"] == standardization
        assert provenance["base_best_sha256"] == file_hash(base_dir/"best.pt") and provenance["base_replay_max_abs_error"] <= 1e-6
        assert provenance["train_n"] == len(train) and provenance["validation_n"] == len(held)
        base = pd.read_csv(directory/"base_predictions.csv")
        validate_frame(base, held)
        same(base.prediction, base_values)
        compare_metrics(base_metrics, json.loads((directory/"base-metrics.json").read_text()))
        history = pd.read_csv(directory/"history.csv")
        epochs = pd.read_csv(directory/"epoch-predictions.csv")
        assert history.epoch.tolist() == [1, 2, 3, 4, 5] and len(epochs) == 5*len(held)
        expected_rows, by_epoch = [], {}
        for epoch in range(1, 6):
            frame = epochs.loc[epochs.epoch == epoch]
            validate_frame(frame, held)
            by_epoch[epoch] = frame.prediction.to_numpy()
            metrics = independent_metrics(held.age_years.to_numpy(), by_epoch[epoch])
            row = history.iloc[epoch-1].to_dict()
            compare_metrics(metrics, {k: row[k] for k in json.loads((directory/"base-metrics.json").read_text())})
            assert row["optimizer_updates"] > 0 and row["optimizer_updates"]+row["amp_skips"] == math.ceil(len(train)/16)
            assert np.isfinite(row["train_loss"]) and row["seconds"] > 0
            same([row["backbone_lr"], row["head_lr"]], [5e-7+(lr-5e-7)*(1+np.cos(np.pi*epoch/5))/2 for lr in [8e-6, 8e-5]])
            expected_rows.append({"epoch": epoch, **metrics})
        decision, checks = independent_decision(expected_rows, base_metrics, spec["guardrails"])
        for row, check in zip(history.to_dict("records"), checks):
            for key, value in check.items():
                if isinstance(value, bool): assert bool(row[key]) == value
                else: same(row[key], value)
        assert decision == json.loads((directory/"selection.json").read_text()) == result["selection"]
        decisions[arm] = decision
        expected_candidate = by_epoch[decision["candidate_epoch"]] if decision["candidate_available"] else base_values
        final = expected_candidate if decision["accepted"] else base_values
        for filename, values in [("candidate_predictions.csv", expected_candidate), ("validation_predictions.csv", final)]:
            frame = pd.read_csv(directory/filename)
            validate_frame(frame, held)
            same(frame.prediction, values)
        compare_metrics(independent_metrics(held.age_years.to_numpy(), final), result["metrics"])
        predictions[arm] = final
        best = torch.load(directory/"best.pt", map_location="cpu")
        accepted = torch.load(directory/"accepted.pt", map_location="cpu")
        last = torch.load(directory/"last.pt", map_location="cpu")
        assert best["epoch"] == decision["candidate_epoch"] and accepted["epoch"] == decision["final_epoch"] and last["epoch"] == 5
        assert best["config"] == accepted["config"] == last["config"] == config
        expected_state = best if decision["accepted"] else base_state
        assert accepted["model"].keys() == expected_state["model"].keys()
        assert all(torch.equal(t, expected_state["model"][k]) for k, t in accepted["model"].items())
        if not decision["candidate_available"]:
            assert all(torch.equal(t, base_state["model"][k]) for k, t in best["model"].items())
        assert all(torch.isfinite(t).all() for t in last["model"].values())
        assert {"optimizer", "scheduler", "scaler", "rng_python", "rng_numpy", "rng_torch", "rng_cuda"} <= last.keys()
        same([g["lr"] for g in last["optimizer"]["param_groups"]], [5e-7, 5e-7])
        optim = json.loads((directory/"optimizer-specification.json").read_text())
        assert len(optim) == 2
        for group, name, lr in zip(optim, ["backbone", "head"], [8e-6, 8e-5]):
            assert group["name"] == name and all(p.startswith(name+".") for p in group["parameters"])
            assert len(group["parameters"]) == len(set(group["parameters"])) and group["elements"] > 0
            same([group["initial_lr"], group["weight_decay"], group["eps"]], [lr, 1e-4, 1e-8])
            same(group["betas"], [.9, .999])
        replay = json.loads((directory/"checkpoint-replay.json").read_text())
        assert replay["all_passed"] and replay["serialized_replay_bitwise_equal"] and replay["accepted_epoch"] == decision["final_epoch"]
        assert replay["original_base_replay_max_abs_error"] <= 1e-6
        weights = independent_weights(train.age_years.to_numpy(), arm)
        audit = json.loads((directory/"sampler-audit.json").read_text())
        assert audit["arm"] == arm and audit["training_n"] == len(train)
        for key, value in {"minimum": weights.min(), "maximum": weights.max(),
            "effective_sample_size": weights.sum()**2/np.square(weights).sum(),
            "expected_45plus_mass": weights[train.age_years.to_numpy() >= 45].sum()/weights.sum()}.items(): same(audit[key], value)
        assert len(audit["age_bins"]) == train.age_bin.nunique()
        for row in audit["age_bins"]:
            mask = train.age_bin.to_numpy() == row["age_bin"]
            assert row["n"] == mask.sum()
            same([row["mean_weight"], row["expected_sampling_mass"]], [weights[mask].mean(), weights[mask].sum()/weights.sum()])
        cam = json.loads((directory/"cam-summary.json").read_text())
        assert cam["model_fold"] == 0 and cam["accepted_epoch"] == decision["final_epoch"] and cam["images_private_only"]
        private = pd.read_csv(directory/"private-cam"/"private-case-metadata.csv")
        chosen = []
        for _, part in held.groupby("age_bin", sort=False):
            chosen.extend(sorted(part.sample_id.tolist(), key=lambda sid: hashlib.sha256(("tail-cam-v1|"+sid).encode()).hexdigest())[:2])
        assert set(private.sample_id) == set(chosen) and len(private) == 2*len(chosen) and private.fold.eq(0).all()
        assert private.prediction_fp32.notna().all() and set(private.branch) == {"global", "local"}
        assert len(list((directory/"private-cam").glob("case_*.png"))) == len(chosen)
        for row in cam["branches"]:
            selected = private.loc[private.branch == row["branch"]]
            assert selected.sample_id.is_unique and row["cases"] == len(chosen)
            valid = selected.loc[~selected.degenerate]
            assert row["nondegenerate_cases"] == len(valid)
            for key in ["border_fraction", "central_fraction"]:
                if len(valid): same(row["mean_"+key], valid[key].mean())
                else: assert row["mean_"+key] is None
        sums = json.loads((directory/"checksums.json").read_text())
        assert len(sums) == 16 and all(not n.endswith((".png", ".jpg")) and "private-cam" not in n for n in sums)
        arm_cams[arm] = cam
        del best, accepted, last
    directory = batch/"aggregate"
    result, record = restore(directory, SUMMARY_SCOPE)
    records.append(record)
    provenance = json.loads((directory/"provenance.json").read_text())
    source_proof(provenance, spec)
    assert provenance["spec_sha256"] == file_hash(args.spec) and provenance["manifest_sha256"] == spec["manifest_sha256"]
    frame = pd.read_csv(directory/"fold0_predictions.csv")
    for key in METADATA: assert np.array_equal(frame[key], held[key])
    metrics = json.loads((directory/"metrics.json").read_text())
    assert set(metrics) == set(predictions) and len(frame) == len(held)
    assert set(frame.columns) == {*METADATA, *("prediction_"+n for n in predictions)}
    for name, values in predictions.items():
        same(frame["prediction_"+name], values)
        compare_metrics(independent_metrics(held.age_years.to_numpy(), values), metrics[name])
    assert json.loads((directory/"cam-summary.json").read_text()) == arm_cams
    inputs = json.loads((directory/"input-results.json").read_text())
    sampler_rows = []
    for arm, arm_record in zip(ARMS, records[3:5]):
        assert inputs[arm]["run_id"] == arm_record["run_id"] and inputs[arm]["artifact"] == arm_record["artifact"]
        assert inputs[arm]["checksums_sha256"] == arm_record["checksums_sha256"]
        rows = json.loads((batch/"jobs"/arm/"sampler-audit.json").read_text())["age_bins"]
        sampler_rows.extend({"arm": arm, **row} for row in rows)
    pd.testing.assert_frame_equal(pd.read_csv(directory/"sampler-comparison.csv"), pd.DataFrame(sampler_rows), check_exact=False, rtol=0, atol=1e-12)
    assert record["restored_payloads"] == 10
    table = pd.read_csv(directory/"subgroup-metrics.csv")
    assert len(table) == 3*(held.source.nunique()+held.age_bin.nunique())
    for row in table.to_dict("records"):
        method, column, value = [row.pop(k) for k in ["method", "group", "value"]]
        mask = held[column].to_numpy() == value
        compare_metrics(independent_metrics(held.loc[mask, "age_years"].to_numpy(), predictions[method][mask]),
            {k: None if pd.isna(v) else v for k, v in row.items()})
    intervals = independent_intervals(held, predictions)
    exported = pd.read_csv(directory/"paired-bootstrap.csv").to_dict("records")
    assert len(exported) == len(intervals) == 6
    for row, expected in zip(exported, intervals):
        for key, value in expected.items():
            if isinstance(value, (str, bool, int)): assert row[key] == value
            else: same(row[key], value)
    configure_storage()
    import wandb
    api = wandb.Api(api_key=Path(".secrets/wandb-api-key").read_text().strip(), timeout=30)
    prefix = "orieabyanm-brawijaya-university/orie-dental-age-estimation"
    cloud = {r["run_id"]: api.run(f"{prefix}/{r['run_id']}").state for r in records}
    assert all(v == "finished" for v in cloud.values())
    report = {"verified_at": utc_now(), "all_passed": True, "scope": SUMMARY_SCOPE, "run_id": result["run_id"],
        "wandb_url": result["wandb_url"], "clean_source_commit": provenance["git"]["commit"], "source_sha256": spec["source_sha256"],
        "manifest_sha256": spec["manifest_sha256"], "seed": 20260903, "validation_fold": 0, "validation_images": len(held),
        "validation_groups": held.group_id.nunique(), "independent_epochs_verified": 10,
        "independent_decisions": decisions, "metrics": metrics, "conditional_comparisons": intervals,
        "restored_payloads": sum(r["restored_payloads"] for r in records), "cloud_states": cloud,
        "checkpoint_tensors_and_serialized_replays_match": True, "private_cam_membership_and_fold_match": True,
        "gradcam_pixel_replay_in_this_verifier": False, "radiographs_uploaded": False, "full_cv_launched": False,
        "holdout_evaluated": False}
    write_json(output, report)
    print(json.dumps(report, indent=2))


if __name__ == "__main__": main()
