"""Independently reconstruct scalar search/predictions, tables, CIs and cloud hashes."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

os.environ["CUDA_VISIBLE_DEVICES"] = ""
for variable in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[variable] = "4"
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import numpy as np
import pandas as pd

from dental_age.backbone_study import checked_payload
from dental_age.crossfitted_ensemble import BLEND, COMPARISONS, METHODS, MODELS, SCOPE, load_verified_inputs, membership_hash, verify_spec
from dental_age.provenance import environment, file_hash, utc_now, write_json
from dental_age.tracking import configure_storage


def same(actual, expected):
    if not np.allclose(actual, expected, rtol=0, atol=1e-12):
        raise ValueError("Independent numerical reconstruction differs")


def independent_metrics(y, values):
    error = values-y
    bins = np.searchsorted([0, 10, 18, 30, 45, 60, np.inf], y, side="right") - 1
    per_bin = {b: np.abs(error[bins == b]).mean() for b in np.unique(bins)}
    tail = [value for b, value in per_bin.items() if b >= 4]
    historical = [value for b, value in per_bin.items() if b >= 3]
    mae, macro = np.abs(error).mean(), np.mean(list(per_bin.values()))
    return {"mae": float(mae), "rmse": float(np.sqrt(np.mean(error**2))),
            "r2": float(1-np.sum(error**2)/np.sum((y-y.mean())**2)) if len(y) > 1 and y.std() > 0 else None,
            "bias": float(error.mean()), "macro_mae": float(macro), "prediction_std": float(values.std()), "n": len(y),
            "tail_45plus_macro_mae": float(np.mean(tail)) if tail else None,
            "historical_tail_30plus_macro_mae": float(np.mean(historical)) if historical else None,
            **{f"within_{t}y": float((np.abs(error) <= t).mean()) for t in (1, 2, 5)},
            "composite": float(.5*mae+.5*macro)}


def compare_metrics(actual, stored):
    for key, value in stored.items():
        if value is None:
            if actual[key] is not None:
                raise ValueError("Independent metric nullability differs")
        else:
            same(actual[key], value)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--spec", default="configs/stage08a-crossfit.yaml")
    parser.add_argument("--output", default="artifacts/stage08a-crossfit-verification.json")
    args = parser.parse_args()
    spec, fixed = verify_spec(args.spec)
    output = Path(args.output)
    if output.exists() or not output.resolve().is_relative_to(Path.cwd().resolve()):
        raise SystemExit("Use a new project-local verification path")
    directory = Path(spec["output"])
    result, sums = checked_payload(directory, SCOPE)
    if json.loads((directory / "status.json").read_text())["status"] != "complete":
        raise ValueError("Analysis is not complete")
    provenance = json.loads((directory / "provenance.json").read_text())
    if (provenance["git"]["dirty"] or provenance["spec_sha256"] != file_hash(args.spec)
            or provenance["manifest_sha256"] != spec["manifest_sha256"]
            or provenance["environment"]["packages"] != environment()["packages"]):
        raise ValueError("Analysis provenance differs")
    for path, digest in {**spec["source_sha256"], args.spec: file_hash(args.spec)}.items():
        content = subprocess.check_output(["git", "show", f"{provenance['git']['commit']}:{path}"])
        if hashlib.sha256(content).hexdigest() != digest:
            raise ValueError("Analysis sources differ from clean recorded commit")
    restored = Path("artifacts/restored") / result["run_id"]
    restore = json.loads((restored / "RESTORE_VERIFICATION.json").read_text())
    if (not restore["all_sha256_match"] or restore["artifact"] != result["artifact"]
            or json.loads((restored / "checksums.json").read_text()) != sums):
        raise ValueError("Analysis cloud restore differs")
    for name, digest in sums.items():
        target = (restored / name).resolve()
        if not target.is_relative_to(restored.resolve()) or file_hash(target) != digest:
            raise ValueError("Analysis restored payload differs")
    manifest, bases, inputs = load_verified_inputs(spec, fixed)
    frame = pd.read_csv(directory / "oof_predictions.csv")
    for column in manifest[["sample_id", "age_years", "source", "age_bin", "group_id", "cv_fold"]]:
        if not np.array_equal(frame[column].to_numpy(), manifest[column].to_numpy()):
            raise ValueError("Exported development membership differs")
    y = manifest.age_years.to_numpy(dtype=float)
    a, b = (bases[name] for name in MODELS)
    expected = {MODELS[0]: a, MODELS[1]: b, BLEND: (a+b)/2,
                **{method: np.full(len(y), np.nan) for method in METHODS}}
    weights = pd.read_csv(directory / "selected-weights.csv")
    curves = pd.read_csv(directory / "meta-training-curves.csv")
    splits = json.loads((directory / "split-audit.json").read_text())
    if len(weights) != 10 or len(curves) != 505 or len(splits) != 5:
        raise ValueError("Incomplete cross-fitting search or split audit")
    weight_records = []
    for fold in range(5):
        held = manifest.cv_fold.to_numpy() == fold
        train = ~held
        split = splits[fold]
        assert split["held_fold"] == fold
        assert split["meta_train_membership_sha256"] == membership_hash(manifest.loc[train])
        assert split["held_membership_sha256"] == membership_hash(manifest.loc[held])
        assert split["meta_train_n"] == train.sum() and split["held_n"] == held.sum()
        assert split["meta_train_groups"] == manifest.loc[train, "group_id"].nunique()
        assert split["held_groups"] == manifest.loc[held, "group_id"].nunique()
        assert not set(manifest.loc[train, "group_id"]) & set(manifest.loc[held, "group_id"])
        counts = manifest.loc[train, "age_bin"].value_counts().to_dict()
        assert all(counts.get(key, 0) == value for key, value in split["meta_train_age_bin_counts"].items())
        bins = np.searchsorted([0, 10, 18, 30, 45, 60, np.inf], y[train], side="right") - 1
        grid, scores = np.linspace(0., 1., 101), []
        # Separate scalar loop, rather than the study's vectorized weight_curve/cross_fit.
        for w in grid:
            errors = np.abs(w*a[train]+(1-w)*b[train]-y[train])
            mae = errors.mean()
            macro = np.mean([errors[bins == group].mean() for group in np.unique(bins)])
            scores.append((mae, macro, .5*mae+.5*macro))
        scores = np.asarray(scores)
        saved_curve = curves.loc[curves.held_fold == fold]
        same(saved_curve.weight_dinov3, grid)
        same(saved_curve.weight_imagenet, 1-grid)
        same(saved_curve[["mae", "macro_mae", "composite"]], scores)
        for method, column in [(METHODS[0], 0), (METHODS[1], 2)]:
            selected = int(np.argmin(scores[:, column]))
            row = weights.loc[(weights.method == method) & (weights.held_fold == fold)]
            assert len(row) == 1
            row = row.iloc[0]
            assert int(row.grid_index) == selected
            same(row.weight_dinov3, grid[selected])
            same(row.weight_imagenet, 1-grid[selected])
            same(row[["mae", "macro_mae", "composite"]].to_numpy(dtype=float), scores[selected])
            for key in ("meta_train_n", "held_n", "meta_train_groups", "held_groups",
                        "meta_train_membership_sha256", "held_membership_sha256"):
                assert row[key] == split[key]
            expected[method][held] = grid[selected]*a[held]+(1-grid[selected])*b[held]
            weight_records.append(row.to_dict())
    metrics = json.loads((directory / "metrics.json").read_text())
    if set(metrics) != set(expected) or set(frame.columns) != {*manifest[["sample_id", "age_years", "source", "age_bin", "group_id", "cv_fold"]].columns,
                                                           *(f"prediction_{name}" for name in expected)}:
        raise ValueError("Unexpected method, diagnostic prediction or full-data refit")
    for name, values in expected.items():
        same(frame[f"prediction_{name}"], values)
        compare_metrics(independent_metrics(y, values), metrics[name])
        compare_metrics(independent_metrics(y, values), result["metrics"][name])
    fold_rows = pd.read_csv(directory / "fold_metrics.csv")
    subgroup_rows = pd.read_csv(directory / "subgroup_metrics.csv")
    assert len(fold_rows) == 25 and len(subgroup_rows) == 40
    for row in fold_rows.to_dict("records"):
        mask = manifest.cv_fold.to_numpy() == row.pop("fold")
        values = expected[row.pop("method")]
        compare_metrics(independent_metrics(y[mask], values[mask]), row)
    for row in subgroup_rows.to_dict("records"):
        mask = manifest[row.pop("group")].to_numpy() == row.pop("value")
        values = expected[row.pop("method")]
        compare_metrics(independent_metrics(y[mask], values[mask]), {k: None if pd.isna(v) else v for k, v in row.items()})
    # Recompute paired group differences directly; no reuse of the study bootstrap.
    _, inverse = np.unique(manifest.group_id.astype(str), return_inverse=True)
    counts = np.bincount(inverse)
    draws = np.random.default_rng(spec["seed"]).integers(0, len(counts), size=(spec["bootstrap_draws"], len(counts)))
    comparisons = pd.read_csv(directory / "paired-bootstrap.csv").to_dict("records")
    assert [(r["candidate"], r["reference"]) for r in comparisons] == COMPARISONS
    for i, row in enumerate(comparisons):
        delta = np.abs(expected[row["candidate"]]-y)-np.abs(expected[row["reference"]]-y)
        total = np.bincount(inverse, weights=delta)
        interval = np.quantile(total[draws].sum(axis=1)/counts[draws].sum(axis=1), [.025, .975])
        same(row["mae_difference"], delta.mean())
        same([row["conditional_ci95_low"], row["conditional_ci95_high"]], interval)
        assert row["role"] == ("primary" if i == 0 else "secondary") and row["multiplicity_adjusted"] is False
        assert row["resampled_groups"] == len(counts) and row["bootstrap_draws"] == spec["bootstrap_draws"]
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
             "manifest_sha256": spec["manifest_sha256"], "metrics": metrics, "weights": weight_records,
             "bootstrap": comparisons, "folds": fold_rows.to_dict("records"),
             "subgroups": [{k: None if pd.isna(v) else v for k, v in row.items()} for row in subgroup_rows.to_dict("records")],
             "inputs": inputs, "restored_analysis_payloads": len(sums),
             "restored_input_payloads": sum(r["restored_payloads"] for r in inputs.values()),
             "all_sha256_match": True, "independent_grid_predictions_metrics_tables_match": True,
             "independent_group_bootstrap_match": True, "clean_source_commit_matches": True,
             "meta_train_held_group_overlap": 0, "new_training_jobs": 0, "remote_runs": remote}
    write_json(output, proof)
    print(json.dumps({"output": str(output), "analysis_payloads": len(sums), "input_payloads": proof["restored_input_payloads"],
                      "remote_runs_finished": len(remote), "all_passed": True}, indent=2))


if __name__ == "__main__":
    main()
