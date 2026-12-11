"""Independently verify all 08E folds, restored payloads, fixed formulas and CIs."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

os.environ["CUDA_VISIBLE_DEVICES"] = ""
for variable in ["OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"]:
    os.environ[variable] = "4"
sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"src"))
import numpy as np
import pandas as pd
from verify_crossfitted_ensemble import compare_metrics, independent_metrics, same
from dental_age.cross_validation import combine_predictions
from dental_age.fixed_ensemble import load_inputs as load_global_inputs
from dental_age.provenance import environment, file_hash, utc_now, write_json
from dental_age.representation_cv import (COMPARISONS, DUAL, GATE, GD_BLEND, GLOBAL, LETTER,
    METHODS, OOF_SCOPE, PRIMARY, SD_BLEND, STRETCH, SUMMARY_SCOPE, VARIANTS,
    cv_config, cv_jobs, validate_fold, verify_cv)
from dental_age.three_model_ensemble import checked_restore
from dental_age.tracking import configure_storage


def verified_bundle(directory, scope):
    directory = Path(directory)
    result = json.loads((directory/"result.json").read_text())
    _, record = checked_restore(directory, {**result, "checksums_sha256": file_hash(directory/"checksums.json")}, scope)
    provenance = json.loads((directory/"provenance.json").read_text())
    assert not provenance["git"]["dirty"]
    assert provenance["environment"]["packages"] == environment()["packages"]
    for path, digest in provenance["source_sha256"].items():
        content = subprocess.check_output(["git", "show", f"{provenance['git']['commit']}:{path}"])
        assert hashlib.sha256(content).hexdigest() == digest == file_hash(path)
    return result, record


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--spec", default="configs/representation-cv.yaml")
    parser.add_argument("--output", default="artifacts/representation-cv-verification.json")
    args = parser.parse_args()
    output = Path(args.output)
    if output.exists() or not output.resolve().is_relative_to(Path.cwd().resolve()):
        raise SystemExit("Use a new project-local verification output")
    spec, _, global_spec = verify_cv(args.spec)
    batch = Path(spec["output"])
    state = json.loads((batch/"status.json").read_text())
    assert state["status"] in {"independent-verification", "complete"}
    manifest, bases, global_records = load_global_inputs(global_spec)
    records, parts, fold_records = list(global_records.values()), {v: [] for v in VARIANTS}, {v: [] for v in VARIANTS}
    for key, variant, fold in cv_jobs(spec):
        entry = state["jobs"][key]
        assert entry["status"] == ("reused" if fold == 0 else "complete")
        config = cv_config(args.spec, variant, fold)
        record, prediction = validate_fold(entry["directory"], config, manifest)
        saved = json.loads((Path(entry["directory"])/"config.json").read_text())
        _, restored = verified_bundle(entry["directory"], saved["scope"])
        records.append(restored)
        parts[variant].append(prediction)
        fold_records[variant].append(record)
        original_optimizer = Path(spec["fold0"][variant]["directory"])/"optimizer-specification.json"
        assert json.loads(original_optimizer.read_text()) == json.loads((Path(entry["directory"])/"optimizer-specification.json").read_text())
    new = {}
    for variant in VARIANTS:
        directory = batch/"aggregates"/variant
        _, restored = verified_bundle(directory, OOF_SCOPE)
        records.append(restored)
        expected = combine_predictions(parts[variant], manifest)
        frame = pd.read_csv(directory/"oof_predictions.csv")
        pd.testing.assert_frame_equal(frame, expected, check_exact=False, atol=1e-12, rtol=0)
        stored = json.loads((directory/"metrics.json").read_text())
        compare_metrics(independent_metrics(frame.age_years.to_numpy(), frame.prediction.to_numpy()), stored["model"])
        for row in json.loads((directory/"subgroup-metrics.json").read_text()):
            mask = frame[row["group"]].to_numpy() == row["value"]
            values = {("tail_45plus_macro_mae" if k == "adult_tail_macro_mae" else k): v for k, v in row.items() if k not in {"group", "value"}}
            compare_metrics(independent_metrics(frame.loc[mask, "age_years"].to_numpy(), frame.loc[mask, "prediction"].to_numpy()), values)
        assert json.loads((directory/"input-runs.json").read_text()) == fold_records[variant]
        table = pd.read_csv(directory/"fold_metrics.csv")
        assert len(table) == 5
        for row in table.to_dict("records"):
            fold = row.pop("fold")
            record = fold_records[variant][fold]
            for key in ["run_id", "best_epoch", "completed_epochs", "optimizer_updates", "amp_skips", "measured_epoch_seconds"]:
                value = row.pop(key)
                if isinstance(value, str): assert value == record[key]
                else: same(value, record[key])
            mask = frame.cv_fold.to_numpy() == fold
            compare_metrics(independent_metrics(frame.loc[mask, "age_years"].to_numpy(), frame.loc[mask, "prediction"].to_numpy()),
                {k: None if pd.isna(v) else v for k, v in row.items()})
        new[variant] = frame.prediction.to_numpy(dtype=float)
    directory = batch/"aggregate"
    result, restored = verified_bundle(directory, SUMMARY_SCOPE)
    records.append(restored)
    provenance = json.loads((directory/"provenance.json").read_text())
    assert provenance["spec_sha256"] == file_hash(args.spec) and provenance["manifest_sha256"] == spec["manifest_sha256"]
    assert hashlib.sha256(subprocess.check_output(["git", "show", f"{provenance['git']['commit']}:{args.spec}"])).hexdigest() == file_hash(args.spec)
    y = manifest.age_years.to_numpy(dtype=float)
    a, b = bases["convnext_tiny_dinov3"], bases["convnext_tiny_imagenet"]
    g, d = (a+b)/2, new[DUAL]
    weight = 1/(1+np.exp(-np.clip(((g+d)/2-45)/2, -30, 30)))
    expected = {STRETCH: a, LETTER: new[LETTER], DUAL: d, GLOBAL: g,
        SD_BLEND: (a+d)/2, GD_BLEND: (g+d)/2, GATE: (1-weight)*g+weight*d}
    frame = pd.read_csv(directory/"oof_predictions.csv")
    metadata = ["sample_id", "age_years", "source", "age_bin", "group_id", "cv_fold"]
    assert set(frame.columns) == {*metadata, *(f"prediction_{m}" for m in METHODS), "historical_sigmoid_dual_weight"}
    for name in metadata:
        assert np.array_equal(frame[name].to_numpy(), manifest[name].to_numpy())
    same(frame.historical_sigmoid_dual_weight, weight)
    metrics = json.loads((directory/"metrics.json").read_text())
    assert set(metrics) == set(METHODS)
    for method, values in expected.items():
        same(frame[f"prediction_{method}"], values)
        compare_metrics(independent_metrics(y, values), metrics[method])
    for filename, kind in [("fold_metrics.csv", "fold"), ("subgroup_metrics.csv", "subgroup")]:
        table = pd.read_csv(directory/filename)
        assert len(table) == (35 if kind == "fold" else 7*(manifest.source.nunique()+manifest.age_bin.nunique()))
        for row in table.to_dict("records"):
            method = row.pop("method")
            mask = (manifest.cv_fold.to_numpy() == row.pop("fold") if kind == "fold"
                else manifest[row.pop("group")].to_numpy() == row.pop("value"))
            compare_metrics(independent_metrics(y[mask], expected[method][mask]), {k: None if pd.isna(v) else v for k, v in row.items()})
    _, groups = np.unique(manifest.group_id.astype(str), return_inverse=True)
    counts = np.bincount(groups)
    draws = np.random.default_rng(20260903).integers(0, len(counts), (1000, len(counts)))
    table = pd.read_csv(directory/"paired-bootstrap.csv")
    assert list(zip(table.candidate, table.reference)) == COMPARISONS
    for row in table.itertuples():
        delta = np.abs(expected[row.candidate]-y)-np.abs(expected[row.reference]-y)
        totals = np.bincount(groups, weights=delta)
        ci = np.quantile(totals[draws].sum(axis=1)/counts[draws].sum(axis=1), [.025, .975])
        same(row.mae_difference, delta.mean())
        same([row.conditional_ci95_low, row.conditional_ci95_high], ci)
        assert row.resampled_groups == len(counts) and row.bootstrap_draws == 1000
        assert row.role == ("primary" if (row.candidate, row.reference) == PRIMARY else "secondary")
        assert not row.multiplicity_adjusted
    errors = pd.DataFrame({k: v-y for k, v in expected.items()})
    for filename, values in [("residual-correlation.csv", errors), ("absolute-error-correlation.csv", errors.abs())]:
        saved = pd.read_csv(directory/filename, index_col=0)
        assert saved.index.tolist() == saved.columns.tolist() == METHODS
        same(saved, values.corr())
    configure_storage()
    import wandb
    api = wandb.Api(api_key=Path(".secrets/wandb-api-key").read_text().strip(), timeout=30)
    prefix = "orieabyanm-brawijaya-university/orie-dental-age-estimation"
    cloud = {r["run_id"]: api.run(f"{prefix}/{r['run_id']}").state for r in records}
    assert all(v == "finished" for v in cloud.values())
    report = {"verified_at": utc_now(), "all_passed": True, "run_id": result["run_id"], "wandb_url": result["wandb_url"],
        "clean_source_commit": provenance["git"]["commit"], "source_sha256": spec["source_sha256"],
        "manifest_sha256": spec["manifest_sha256"], "development_images": len(manifest), "groups": len(counts),
        "seed": spec["seed"], "new_training_jobs": 8, "reused_fold0_jobs": 2,
        "restored_payloads": sum(r["restored_payloads"] for r in records), "cloud_states": cloud,
        "seven_fixed_formulas_and_all_tables_match": True, "nine_conditional_comparisons_match": True,
        "holdout_evaluated": False, "fusion_parameters_fitted": False}
    write_json(output, report)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
