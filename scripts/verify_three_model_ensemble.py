"""Independent scalar-loop simplex reconstruction, table and cloud verification."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

os.environ["CUDA_VISIBLE_DEVICES"] = ""
for key in ["OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"]:
    os.environ[key] = "4"
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import numpy as np
import pandas as pd

from verify_crossfitted_ensemble import same, compare_metrics, independent_metrics
from dental_age.backbone_study import checked_payload
from dental_age.crossfitted_ensemble import membership_hash
from dental_age.provenance import environment, file_hash, utc_now, write_json
from dental_age.three_model_ensemble import (COMPARISONS, METHODS, MODELS_THREE, SCOPE, THREE, TWO,
                                           checked_restore, load_inputs, verify_spec)
from dental_age.tracking import configure_storage


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--spec", default="configs/stage08a-three-model.yaml")
    parser.add_argument("--output", default="artifacts/stage08a-three-model-verification.json")
    args = parser.parse_args()
    spec, parent, fixed = verify_spec(args.spec)
    output = Path(args.output)
    if output.exists() or not output.resolve().is_relative_to(Path.cwd().resolve()):
        raise SystemExit("Use a new project-local verification path")
    directory = Path(spec["output"])
    result, sums = checked_payload(directory, SCOPE)
    assert json.loads((directory / "status.json").read_text())["status"] == "complete"
    checked_restore(directory, {**result, "checksums_sha256": file_hash(directory / "checksums.json")}, SCOPE)
    provenance = json.loads((directory / "provenance.json").read_text())
    assert not provenance["git"]["dirty"] and provenance["spec_sha256"] == file_hash(args.spec)
    assert provenance["manifest_sha256"] == parent["manifest_sha256"]
    assert provenance["environment"]["packages"] == environment()["packages"]
    for path, digest in {**spec["source_sha256"], args.spec: file_hash(args.spec)}.items():
        content = subprocess.check_output(["git", "show", f"{provenance['git']['commit']}:{path}"])
        assert hashlib.sha256(content).hexdigest() == digest
    manifest, bases, controls, inputs = load_inputs(spec, parent, fixed)
    frame = pd.read_csv(directory / "oof_predictions.csv")
    metadata = ["sample_id", "age_years", "source", "age_bin", "group_id", "cv_fold"]
    for column in metadata:
        assert np.array_equal(frame[column].to_numpy(), manifest[column].to_numpy())
    y = manifest.age_years.to_numpy(dtype=float)
    a, b, c = [bases[name] for name in MODELS_THREE]
    expected = {**bases, **controls, **{name: np.full(len(y), np.nan) for name in METHODS}}
    # Independent integer-coordinate enumeration; no call to simplex_grid/cross_fit.
    coordinates = [(i, j, k) for i in range(21) for j in range(21) for k in range(21) if i+j+k == 20]
    grid = np.asarray(coordinates, dtype=float)/20
    weights = pd.read_csv(directory / "selected-weights.csv")
    curves = pd.read_csv(directory / "meta-training-curves.csv")
    splits = json.loads((directory / "split-audit.json").read_text())
    assert len(weights) == 10 and len(curves) == 1155 and len(splits) == 5
    for fold in range(5):
        held = manifest.cv_fold.to_numpy() == fold
        train = ~held
        split = splits[fold]
        assert split["held_fold"] == fold and split["meta_train_n"] == train.sum() and split["held_n"] == held.sum()
        for mask, prefix in [(train, "meta_train"), (held, "held")]:
            assert split[f"{prefix}_membership_sha256"] == membership_hash(manifest.loc[mask])
            assert split[f"{prefix}_groups"] == manifest.loc[mask, "group_id"].nunique()
        assert not set(manifest.loc[train, "group_id"]) & set(manifest.loc[held, "group_id"])
        bins = np.searchsorted([0, 10, 18, 30, 45, 60, np.inf], y[train], side="right")-1
        scores = []
        for wd, wi, we in grid:
            errors = np.abs(wd*a[train]+wi*b[train]+we*c[train]-y[train])
            mae = errors.mean()
            macro = np.mean([errors[bins == group].mean() for group in np.unique(bins)])
            scores.append([mae, macro, .5*(mae+macro)])
        scores = np.asarray(scores)
        saved = curves.loc[curves.held_fold == fold]
        same(saved[["weight_dinov3", "weight_imagenet", "weight_efficientnet"]], grid)
        same(saved.grid_index, np.arange(231))
        same(saved[["mae", "macro_mae", "composite"]], scores)
        for method in METHODS:
            subset = np.flatnonzero(grid[:, 2] == 0) if method == TWO else np.arange(231)
            index = int(subset[np.argmin(scores[subset, 0])])
            row = weights.loc[(weights.method == method) & (weights.held_fold == fold)]
            assert len(row) == 1
            row = row.iloc[0]
            assert int(row.grid_index) == index and row.candidate_count == len(subset)
            assert row.exact_minimum_ties == (scores[subset, 0] == scores[index, 0]).sum()
            same(row[["weight_dinov3", "weight_imagenet", "weight_efficientnet"]].to_numpy(dtype=float), grid[index])
            same(row[["mae", "macro_mae", "composite"]].to_numpy(dtype=float), scores[index])
            for key, value in split.items():
                assert row[key] == value
            wd, wi, we = grid[index]
            expected[method][held] = wd*a[held]+wi*b[held]+we*c[held]
    assert set(frame.columns) == {*metadata, *(f"prediction_{m}" for m in expected)}
    metrics = json.loads((directory / "metrics.json").read_text())
    assert set(metrics) == set(expected)
    for name, values in expected.items():
        same(frame[f"prediction_{name}"], values)
        compare_metrics(independent_metrics(y, values), metrics[name])
        compare_metrics(independent_metrics(y, values), result["metrics"][name])
    folds = pd.read_csv(directory / "fold_metrics.csv")
    subgroups = pd.read_csv(directory / "subgroup_metrics.csv")
    assert len(folds) == 40 and len(subgroups) == 64
    for row in folds.to_dict("records"):
        mask = manifest.cv_fold.to_numpy() == row.pop("fold")
        values = expected[row.pop("method")]
        compare_metrics(independent_metrics(y[mask], values[mask]), row)
    for row in subgroups.to_dict("records"):
        mask = manifest[row.pop("group")].to_numpy() == row.pop("value")
        values = expected[row.pop("method")]
        compare_metrics(independent_metrics(y[mask], values[mask]), {k: None if pd.isna(v) else v for k, v in row.items()})
    residual = np.column_stack([bases[name]-y for name in MODELS_THREE])
    correlations = {}
    for key, array in [("base_residual_correlation", residual), ("base_absolute_error_correlation", np.abs(residual))]:
        saved = pd.read_csv(directory / f"{key}.csv", index_col="method")
        assert saved.index.tolist() == MODELS_THREE and saved.columns.tolist() == MODELS_THREE
        same(saved, np.corrcoef(array, rowvar=False))
        correlations[key] = saved.to_dict()
    _, inverse = np.unique(manifest.group_id.astype(str), return_inverse=True)
    counts = np.bincount(inverse)
    draws = np.random.default_rng(spec["seed"]).integers(0, len(counts), size=(1000, len(counts)))
    comparisons = pd.read_csv(directory / "paired-bootstrap.csv").to_dict("records")
    assert [(r["candidate"], r["reference"]) for r in comparisons] == COMPARISONS
    for i, row in enumerate(comparisons):
        delta = np.abs(expected[row["candidate"]]-y)-np.abs(expected[row["reference"]]-y)
        sums_by_group = np.bincount(inverse, weights=delta)
        interval = np.quantile(sums_by_group[draws].sum(axis=1)/counts[draws].sum(axis=1), [.025, .975])
        same(row["mae_difference"], delta.mean())
        same([row["conditional_ci95_low"], row["conditional_ci95_high"]], interval)
        assert row["role"] == ("primary" if i == 0 else "secondary") and row["multiplicity_adjusted"] is False
        assert row["resampled_groups"] == len(counts) and row["bootstrap_draws"] == 1000
    configure_storage()
    import wandb
    key = os.environ.get("WANDB_API_KEY") or Path(".secrets/wandb-api-key").read_text().strip()
    api = wandb.Api(api_key=key, timeout=30)
    remote = []
    for record in [result, *inputs.values()]:
        run = api.run("orieabyanm-brawijaya-university/orie-dental-age-estimation/"+record["run_id"])
        assert run.state == "finished"
        remote.append({"id": run.id, "state": run.state, "url": run.url})
    proof = {"verified_at": utc_now(), "result": result, "source_git": provenance["git"],
             "manifest_sha256": parent["manifest_sha256"], "metrics": metrics,
             "weights": weights.to_dict("records"), "bootstrap": comparisons, "folds": folds.to_dict("records"),
             "subgroups": [{k: None if pd.isna(v) else v for k, v in row.items()} for row in subgroups.to_dict("records")],
             **correlations, "inputs": inputs, "restored_analysis_payloads": len(sums),
             "restored_input_payloads": sum(r["restored_payloads"] for r in inputs.values()),
             "all_sha256_match": True, "independent_simplex_predictions_tables_match": True,
             "independent_group_bootstrap_match": True, "clean_source_commit_matches": True,
             "meta_train_held_group_overlap": 0, "new_training_jobs": 0, "remote_runs": remote}
    write_json(output, proof)
    print(json.dumps({"output": str(output), "analysis_payloads": len(sums), "input_payloads": proof["restored_input_payloads"],
                      "remote_runs_finished": len(remote), "all_passed": True}, indent=2))


if __name__ == "__main__":
    main()
