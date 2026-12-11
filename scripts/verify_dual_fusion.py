"""Independent 08F scalar-grid fits, cloud JSON replay, tables and grouped CIs."""
import argparse
import hashlib
import itertools
import json
import os
from pathlib import Path
import subprocess
import sys

os.environ["CUDA_VISIBLE_DEVICES"] = ""
for name in ["OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"]:
    os.environ[name] = "4"
sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"src"))
import numpy as np
import pandas as pd
from scipy.special import expit
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from verify_crossfitted_ensemble import compare_metrics, independent_metrics, same
from dental_age.crossfitted_ensemble import membership_hash
from dental_age.dual_fusion import (COMPARISONS, CONSTANT, CONTROLS, DUAL, FEATURES, GLOBAL,
    LOGISTIC, METADATA, METHODS, PIECEWISE, PRIMARY, SCOPE, SIGMOID, load_inputs, meta_runtime, predict_rule, verify_spec)
from dental_age.provenance import environment, file_hash, utc_now, write_json
from dental_age.three_model_ensemble import checked_restore
from dental_age.tracking import configure_storage


def independent_search(g, d, y, params):
    grid = np.linspace(params["constant_grid_min"], params["constant_grid_max"], params["constant_grid_points"])
    scores = [float(np.abs((1-w)*g+w*d-y).mean()) for w in grid]
    selected = min(range(len(scores)), key=lambda i: scores[i])
    return float(grid[selected]), {"mae_curve": scores, "grid_index": selected, "candidate_count": len(grid),
        "exact_minimum_ties": sum(s == scores[selected] for s in scores)}


def compare_search(actual, expected):
    for key in ["grid_index", "candidate_count", "exact_minimum_ties"]:
        assert actual[key] == expected[key], key
    same(actual["mae_curve"], expected["mae_curve"])


def independent_fit(method, g, d, y, held_g, held_d, params):
    def x(a, b): return np.column_stack([a, b, (a+b)/2, b-a, np.abs(b-a)])
    train_x, held_x = x(g, d), x(held_g, held_d)
    expected, detail = {}, {}
    if method in [CONSTANT, PIECEWISE]:
        global_w, curve = independent_search(g, d, y, params)
        expected["dual_weight"] = global_w
        detail["global_search"] = curve
        weight = np.full(len(held_g), global_w)
        if method == PIECEWISE:
            bins = np.digitize((g+d)/2, params["predicted_age_boundaries"], right=False)
            learned, records = [], []
            for index in range(5):
                mask = bins == index
                n = int(mask.sum())
                raw, curve = independent_search(g[mask], d[mask], y[mask], params) if n >= params["piecewise_min_n"] else (global_w, None)
                fraction = n/(n+params["piecewise_shrink_n"])
                final = fraction*raw+(1-fraction)*global_w
                learned.append(final)
                records.append({"n_meta_train": n, "raw_weight": raw, "final_weight": final, "search": curve})
            expected["bin_weights"], detail["bins"] = learned, records
            weight = np.asarray(learned)[np.digitize((held_g+held_d)/2, params["predicted_age_boundaries"], right=False)]
    elif method == SIGMOID:
        candidates = [dict(zip(["threshold", "temperature", "min_weight", "max_weight"], row)) for row in itertools.product(
            params["sigmoid_thresholds"], params["sigmoid_temperatures"], params["sigmoid_min_weights"], params["sigmoid_max_weights"]) if row[3] >= row[2]]
        scores = []
        for candidate in candidates:
            w = candidate["min_weight"]+(candidate["max_weight"]-candidate["min_weight"])*expit(
                np.clip(((g+d)/2-candidate["threshold"])/candidate["temperature"], *params["sigmoid_clip"]))
            scores.append(float(np.abs((1-w)*g+w*d-y).mean()))
        selected = min(range(len(scores)), key=lambda i: scores[i])
        p = candidates[selected]
        expected["parameters"] = p
        detail["search"] = {"grid_index": selected, "candidate_count": len(scores), "mae_curve": scores,
            "exact_minimum_ties": sum(s == scores[selected] for s in scores)}
        weight = p["min_weight"]+(p["max_weight"]-p["min_weight"])*expit(np.clip(
            ((held_g+held_d)/2-p["threshold"])/p["temperature"], *params["sigmoid_clip"]))
    else:
        target = (np.abs(d-y) < np.abs(g-y)).astype(int)
        detail["dual_win_fraction_meta_train"] = float(target.mean())
        if len(np.unique(target)) == 1:
            expected["constant_probability"] = float(target[0])
            detail["single_class_fallback"] = True
            weight = np.full(len(held_g), target[0], dtype=float)
        else:
            model = make_pipeline(StandardScaler(**params["scaler"]), LogisticRegression(**params["classifier"]))
            model.fit(train_x, target)
            expected.update(scaler_mean=model[0].mean_.tolist(), scaler_scale=model[0].scale_.tolist(),
                coefficients=model[-1].coef_[0].tolist(), intercept=float(model[-1].intercept_[0]),
                classes=model[-1].classes_.tolist(), n_iter=model[-1].n_iter_.tolist())
            detail["single_class_fallback"] = False
            weight = model.predict_proba(held_x)[:, 1]
    return (1-weight)*held_g+weight*held_d, weight, expected, detail


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--spec", default="configs/stage08f-fusion.yaml")
    parser.add_argument("--output", default="artifacts/stage08f-fusion-verification.json")
    args = parser.parse_args()
    output = Path(args.output)
    if output.exists() or not output.resolve().is_relative_to(Path.cwd().resolve()):
        raise SystemExit("Use a new project-local verification output")
    spec, parent = verify_spec(args.spec)
    directory = Path(spec["output"])
    result = json.loads((directory/"result.json").read_text())
    _, bundle = checked_restore(directory, {**result, "checksums_sha256": file_hash(directory/"checksums.json")}, SCOPE)
    assert json.loads((directory/"status.json").read_text())["status"] in {"independent-verification", "complete"}
    provenance = json.loads((directory/"provenance.json").read_text())
    assert not provenance["git"]["dirty"] and provenance["environment"]["packages"] == environment()["packages"]
    assert provenance["spec_sha256"] == file_hash(args.spec) and provenance["manifest_sha256"] == spec["manifest_sha256"]
    assert provenance["meta_runtime"] == meta_runtime()
    for path, digest in {**spec["source_sha256"], args.spec: file_hash(args.spec)}.items():
        content = subprocess.check_output(["git", "show", f"{provenance['git']['commit']}:{path}"])
        assert hashlib.sha256(content).hexdigest() == digest
    manifest, controls, inputs = load_inputs(spec, parent)
    frame = pd.read_csv(directory/"oof_predictions.csv")
    for name in METADATA: assert np.array_equal(frame[name], manifest[name])
    y = manifest.age_years.to_numpy(dtype=float)
    g, d = controls[GLOBAL], controls[DUAL]
    restored = Path("artifacts/restored")/result["run_id"]
    states = json.loads((restored/"meta-rules.json").read_text())
    details = json.loads((directory/"meta-fit-details.json").read_text())
    splits = json.loads((directory/"split-audit.json").read_text())
    assert len(states) == len(details) == 20 and len(splits) == 5
    expected = {**controls, **{m: np.full(len(y), np.nan) for m in METHODS}}
    weights = {m: np.full(len(y), np.nan) for m in METHODS}
    checks = []
    for fold in range(5):
        held = manifest.cv_fold.to_numpy() == fold
        train = ~held
        split = splits[fold]
        assert split["held_fold"] == fold and not set(manifest.loc[train, "group_id"]) & set(manifest.loc[held, "group_id"])
        for mask, prefix in [(train, "meta_train"), (held, "held")]:
            assert split[prefix+"_n"] == mask.sum()
            assert split[prefix+"_groups"] == manifest.loc[mask, "group_id"].nunique()
            assert split[prefix+"_membership_sha256"] == membership_hash(manifest.loc[mask])
        for method in METHODS:
            state = states[f"{method}/fold_{fold}"]
            assert state["method"] == method and state["seed"] == 20260903 and state["feature_names"] == FEATURES
            prediction, weight, refit, detail = independent_fit(method, g[train], d[train], y[train], g[held], d[held], spec["parameters"])
            record = next(row for row in details if row["method"] == method and row["held_fold"] == fold)
            for key, value in split.items(): assert record[key] == value
            for key, value in refit.items():
                if key == "parameters": assert state[key] == value
                else: same(state[key], value)
            if method in [CONSTANT, PIECEWISE]:
                compare_search(record["global_search"], detail["global_search"])
                if method == PIECEWISE:
                    for actual, target in zip(record["bins"], detail["bins"]):
                        assert actual["n_meta_train"] == target["n_meta_train"]
                        same([actual["raw_weight"], actual["final_weight"]], [target["raw_weight"], target["final_weight"]])
                        if target["search"] is None: assert actual["search"] is None
                        else: compare_search(actual["search"], target["search"])
            elif method == SIGMOID: compare_search(record["search"], detail["search"])
            else:
                assert not record["warnings"] and record["single_class_fallback"] == detail["single_class_fallback"]
                same(record["dual_win_fraction_meta_train"], detail["dual_win_fraction_meta_train"])
            replay, replay_weights = predict_rule(state, g[held], d[held])
            same(replay, prediction)
            same(replay_weights, weight)
            same(frame.loc[held, f"prediction_{method}"], prediction)
            same(frame.loc[held, f"dual_weight_{method}"], weight)
            expected[method][held], weights[method][held] = prediction, weight
            checks.append({"method": method, "held_fold": fold, "independent_refit_and_downloaded_json_replay_match": True})
    assert set(frame.columns) == {*METADATA, *(f"prediction_{m}" for m in expected), *(f"dual_weight_{m}" for m in METHODS)}
    metrics = json.loads((directory/"metrics.json").read_text())
    assert set(metrics) == set(expected)
    for method, values in expected.items():
        same(frame[f"prediction_{method}"], values)
        compare_metrics(independent_metrics(y, values), metrics[method])
        compare_metrics(independent_metrics(y, values), result["metrics"][method])
    for filename, kind in [("fold_metrics.csv", "fold"), ("subgroup_metrics.csv", "subgroup")]:
        table = pd.read_csv(directory/filename)
        assert len(table) == (40 if kind == "fold" else 8*(manifest.source.nunique()+manifest.age_bin.nunique()))
        for row in table.to_dict("records"):
            method = row.pop("method")
            mask = (manifest.cv_fold.to_numpy() == row.pop("fold") if kind == "fold" else manifest[row.pop("group")].to_numpy() == row.pop("value"))
            compare_metrics(independent_metrics(y[mask], expected[method][mask]), {k: None if pd.isna(v) else v for k, v in row.items()})
    bins = pd.qcut(np.abs(d-g), q=4, labels=False, duplicates="drop") if np.unique(np.abs(d-g)).size > 1 else np.zeros(len(y), dtype=int)
    quartiles = pd.read_csv(directory/"disagreement-quartiles.csv")
    assert len(quartiles) == 8*len(np.unique(bins))
    for row in quartiles.itertuples():
        mask = bins == int(row.quartile[1:])-1
        assert row.n == mask.sum()
        same(row.mae, np.abs(expected[row.method][mask]-y[mask]).mean())
    behavior = pd.read_csv(directory/"gate-behavior.csv")
    assert len(behavior) == 20
    for row in behavior.itertuples():
        mask = np.digitize((g+d)/2, [18, 30, 45, 60], right=False) == row.proxy_bin
        assert row.n == mask.sum()
        if mask.any(): same(row.mean_dual_weight, weights[row.method][mask].mean())
        else: assert pd.isna(row.mean_dual_weight)
    oracle = json.loads((directory/"oracle-diagnostics.json").read_text())
    assert oracle["scope"] == spec["oracle_scope"]
    compare_metrics(independent_metrics(y, np.where(np.abs(d-y) < np.abs(g-y), d, g)), oracle["hard_endpoint"])
    w = np.zeros(len(y))
    mask = np.abs(d-g) > spec["parameters"]["oracle_denominator_epsilon"]
    w[mask] = (y[mask]-g[mask])/(d[mask]-g[mask])
    w = np.clip(w, 0, 1)
    compare_metrics(independent_metrics(y, (1-w)*g+w*d), oracle["continuous_convex"])
    expert = json.loads((directory/"expert-diagnostics.json").read_text())
    ge, de = np.abs(g-y), np.abs(d-y)
    for key, value in {"global_win_fraction": (ge < de).mean(), "dual_win_fraction": (de < ge).mean(),
            "exact_tie_fraction": (ge == de).mean(), "mean_absolute_disagreement": np.abs(d-g).mean(),
            "median_absolute_disagreement": np.median(np.abs(d-g)), "residual_correlation": np.corrcoef(g-y, d-y)[0, 1],
            "absolute_error_correlation": np.corrcoef(ge, de)[0, 1]}.items(): same(expert[key], value)
    _, group = np.unique(manifest.group_id.astype(str), return_inverse=True)
    counts = np.bincount(group)
    draws = np.random.default_rng(20260903).integers(0, len(counts), (1000, len(counts)))
    comparisons = pd.read_csv(directory/"paired-bootstrap.csv")
    assert list(zip(comparisons.candidate, comparisons.reference)) == COMPARISONS
    for row in comparisons.itertuples():
        difference = np.abs(expected[row.candidate]-y)-np.abs(expected[row.reference]-y)
        sums = np.bincount(group, weights=difference)
        ci = np.quantile(sums[draws].sum(axis=1)/counts[draws].sum(axis=1), [.025, .975])
        same(row.mae_difference, difference.mean())
        same([row.conditional_ci95_low, row.conditional_ci95_high], ci)
        assert row.resampled_groups == len(counts) and row.bootstrap_draws == 1000
        assert row.role == ("primary" if (row.candidate, row.reference) == PRIMARY else "secondary")
        assert not row.multiplicity_adjusted
    primary = comparisons.loc[comparisons.role == "primary"].iloc[0]
    assert primary.candidate == result["primary_comparison"]["candidate"] and primary.reference == result["primary_comparison"]["reference"]
    same(primary.mae_difference, result["primary_comparison"]["mae_difference"])
    configure_storage()
    import wandb
    api = wandb.Api(api_key=Path(".secrets/wandb-api-key").read_text().strip(), timeout=30)
    prefix = "orieabyanm-brawijaya-university/orie-dental-age-estimation"
    cloud = {r["run_id"]: api.run(f"{prefix}/{r['run_id']}").state for r in [bundle, *inputs.values()]}
    assert all(v == "finished" for v in cloud.values())
    report = {"verified_at": utc_now(), "all_passed": True, "run_id": result["run_id"], "wandb_url": result["wandb_url"],
        "clean_source_commit": provenance["git"]["commit"], "source_sha256": spec["source_sha256"],
        "manifest_sha256": spec["manifest_sha256"], "development_images": len(manifest), "groups": len(counts),
        "seed": spec["seed"], "independent_meta_refits": checks, "new_bundle_payloads": bundle["restored_payloads"],
        "parent_payloads": sum(r["restored_payloads"] for r in inputs.values()), "cloud_states": cloud,
        "all_tables_oracles_and_eleven_conditional_comparisons_match": True, "full_oof_refit": False,
        "new_training_jobs": 0, "holdout_evaluated": False}
    write_json(output, report)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
