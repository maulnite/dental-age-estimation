"""Independent scalar-grid refits, cloud-rule replay, memberships, metrics and CIs."""
import argparse
import hashlib
import itertools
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
from sklearn.model_selection import StratifiedGroupKFold

from verify_crossfitted_ensemble import compare_metrics, independent_metrics, same
from dental_age.expert_gating import (COMPARISONS, CONTROLS, METADATA, METHODS, PRIMARY, SCOPE,
    load_inputs, membership_hash, predict_rule, verify_spec)
from dental_age.provenance import environment, file_hash, utc_now, write_json
from dental_age.three_model_ensemble import checked_restore
from dental_age.tracking import configure_storage


def independent_fit(method, first, second, y, params):
    """Scalar candidate enumeration; never call the production search/refit API."""
    mean = (first+second)/2
    if method == "cf_agebin_gate":
        global_state, global_detail = independent_fit(METHODS[0], first, second, y, params)
        global_w = global_state["parameters"]["dual_weight"]
        bins = np.digitize(mean, params["predicted_age_boundaries"], right=False)
        weights, records = [], []
        for index in range(5):
            mask = bins == index
            n = int(mask.sum())
            raw, detail = independent_fit(METHODS[0], first[mask], second[mask], y[mask], params) if n >= 10 else (global_state, None)
            raw_w = raw["parameters"]["dual_weight"]
            weight = (n*raw_w+60.*global_w)/(n+60.)
            weights.append(float(weight))
            records.append({"n_meta_train": n, "raw_weight": raw_w, "final_weight": weight, "search": detail})
        return {"method": method, "seed": 20260903, "global_weight": global_w, "bin_weights": weights}, {"global_search": global_detail, "bins": records}
    if method == METHODS[0]:
        grid = [{"dual_weight": w} for w in params["global_dual_weights"]]
    elif method == "cf_sigmoid_gate":
        grid = [dict(zip(["threshold", "temperature", "max_dual_weight"], values)) for values in
            itertools.product(params["sigmoid_thresholds"], params["sigmoid_temperatures"], params["sigmoid_max_dual_weights"])]
    else:
        grid = [dict(zip(["intercept", "slope"], values)) for values in
            itertools.product(params["linear_intercepts"], params["linear_slopes"])]
    scores = []
    for candidate in grid:
        if method == METHODS[0]:
            weight = candidate["dual_weight"]
        elif method == "cf_sigmoid_gate":
            z = np.clip((mean-candidate["threshold"])/candidate["temperature"], -30, 30)
            weight = candidate["max_dual_weight"]/(1+np.exp(-z))
        else:
            weight = np.clip(candidate["intercept"]+candidate["slope"]*mean, 0, 1)
        scores.append(float(np.mean(np.abs((1-weight)*first+weight*second-y))))
    selected = min(range(len(grid)), key=lambda i: scores[i])
    return {"method": method, "seed": 20260903, "parameters": grid[selected]}, {
        "grid_index": selected, "candidate_count": len(scores), "mae_curve": scores,
        "exact_minimum_ties": sum(s == scores[selected] for s in scores)}


def compare_search(actual, expected):
    if "bins" in expected:
        compare_search(actual["global_search"], expected["global_search"])
        assert len(actual["bins"]) == 5
        for a, b in zip(actual["bins"], expected["bins"]):
            assert a["n_meta_train"] == b["n_meta_train"]
            same([a["raw_weight"], a["final_weight"]], [b["raw_weight"], b["final_weight"]])
            if b["search"] is None:
                assert a["search"] is None
            else:
                compare_search(a["search"], b["search"])
    else:
        for key in ["grid_index", "candidate_count", "exact_minimum_ties"]:
            assert actual[key] == expected[key], key
        same(actual["mae_curve"], expected["mae_curve"])


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--spec", default="configs/stage08d-gating.yaml")
    parser.add_argument("--output", default="artifacts/stage08d-gating-verification.json")
    args = parser.parse_args()
    output = Path(args.output)
    if output.exists() or not output.resolve().is_relative_to(Path.cwd().resolve()):
        raise SystemExit("Use a new project-local verification output")
    spec, parent = verify_spec(args.spec)
    directory = Path(spec["output"])
    result = json.loads((directory/"result.json").read_text())
    _, bundle = checked_restore(directory, {**result, "checksums_sha256": file_hash(directory/"checksums.json")}, SCOPE)
    assert json.loads((directory/"status.json").read_text())["status"] == "complete"
    provenance = json.loads((directory/"provenance.json").read_text())
    assert not provenance["git"]["dirty"] and provenance["spec_sha256"] == file_hash(args.spec)
    assert provenance["environment"]["packages"] == environment()["packages"]
    assert provenance["manifest_sha256"] == spec["manifest_sha256"]
    for path, digest in {**spec["source_sha256"], args.spec: file_hash(args.spec)}.items():
        content = subprocess.check_output(["git", "show", f"{provenance['git']['commit']}:{path}"])
        assert hashlib.sha256(content).hexdigest() == digest
    original, bases, records = load_inputs(spec, parent)
    frame = original.copy()
    frame["meta_fold"] = -1
    splitter = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=20260903)
    for fold, (_, held) in enumerate(splitter.split(frame, frame.source+"|"+frame.age_bin, frame.group_id)):
        frame.loc[held, "meta_fold"] = fold
    assert membership_hash(frame) == spec["meta_assignment_sha256"] == provenance["meta_assignment_sha256"]
    saved = pd.read_csv(directory/"validation_predictions.csv")
    for name in METADATA+["meta_fold"]:
        assert np.array_equal(saved[name].to_numpy(), frame[name].to_numpy())
    restored = Path("artifacts/restored")/result["run_id"]
    states = json.loads((restored/"meta-rules.json").read_text())
    details = json.loads((directory/"meta-fit-details.json").read_text())
    splits = json.loads((directory/"split-audit.json").read_text())
    assert len(states) == len(details) == 20 and len(splits) == 5
    y = frame.age_years.to_numpy(dtype=float)
    a, b = [bases[m] for m in CONTROLS[:2]]
    expected = {"stretch_256": a, "dualview_320": b, "fixed_50_50": (a+b)/2,
        **{m: np.full(len(frame), np.nan) for m in METHODS}}
    all_weights = {m: np.full(len(frame), np.nan) for m in METHODS}
    checks = []
    for fold in range(5):
        held = frame.meta_fold.to_numpy() == fold
        train = ~held
        split = splits[fold]
        assert split["held_meta_fold"] == fold
        assert not set(frame.loc[train, "group_id"]) & set(frame.loc[held, "group_id"])
        for mask, prefix in [(train, "meta_train"), (held, "held")]:
            assert split[prefix+"_n"] == mask.sum()
            assert split[prefix+"_groups"] == frame.loc[mask, "group_id"].nunique()
            assert split[prefix+"_membership_sha256"] == membership_hash(frame.loc[mask])
        for method in METHODS:
            state, detail = independent_fit(method, a[train], b[train], y[train], spec["parameters"])
            actual = states[f"{method}/fold_{fold}"]
            assert state["method"] == actual["method"] and actual["seed"] == 20260903
            if method == "cf_agebin_gate":
                same(actual["global_weight"], state["global_weight"])
                same(actual["bin_weights"], state["bin_weights"])
                weight = np.array(state["bin_weights"])[np.digitize((a[held]+b[held])/2, [18, 30, 45, 60])]
            else:
                assert actual["parameters"] == state["parameters"]
                p = state["parameters"]
                mean = (a[held]+b[held])/2
                if method == METHODS[0]:
                    weight = np.full(held.sum(), p["dual_weight"])
                elif method == "cf_sigmoid_gate":
                    weight = p["max_dual_weight"]/(1+np.exp(-np.clip((mean-p["threshold"])/p["temperature"], -30, 30)))
                else:
                    weight = np.clip(p["intercept"]+p["slope"]*mean, 0, 1)
            prediction = (1-weight)*a[held]+weight*b[held]
            row = next(r for r in details if r["method"] == method and r["held_meta_fold"] == fold)
            for key, value in split.items():
                assert row[key] == value
            compare_search(row["search"], detail)
            replay, replay_weights = predict_rule(actual, a[held], b[held])
            same(replay, prediction)
            same(replay_weights, weight)
            same(saved.loc[held, f"prediction_{method}"], prediction)
            same(saved.loc[held, f"dual_weight_{method}"], weight)
            expected[method][held], all_weights[method][held] = prediction, weight
            checks.append({"method": method, "held_meta_fold": fold, "independent_scalar_refit_and_cloud_rule_replay_match": True})
    assert set(saved.columns) == {*METADATA, "meta_fold", *(f"prediction_{m}" for m in expected), *(f"dual_weight_{m}" for m in METHODS)}
    metrics = json.loads((directory/"metrics.json").read_text())
    assert set(metrics) == set(expected)
    for method, values in expected.items():
        same(saved[f"prediction_{method}"], values)
        compare_metrics(independent_metrics(y, values), metrics[method])
        compare_metrics(independent_metrics(y, values), result["metrics"][method])
    for filename, kind in [("meta_fold_metrics.csv", "fold"), ("subgroup_metrics.csv", "subgroup")]:
        table = pd.read_csv(directory/filename)
        assert len(table) == (35 if kind == "fold" else 7*(frame.source.nunique()+frame.age_bin.nunique()))
        for row in table.to_dict("records"):
            method = row.pop("method")
            mask = (frame.meta_fold.to_numpy() == row.pop("meta_fold") if kind == "fold"
                else frame[row.pop("group")].to_numpy() == row.pop("value"))
            compare_metrics(independent_metrics(y[mask], expected[method][mask]), {k: None if pd.isna(v) else v for k, v in row.items()})
    oracle = json.loads((directory/"hard-oracle.json").read_text())
    assert oracle["scope"] == "nondeployable_hard_endpoint_selection_using_true_labels"
    compare_metrics(independent_metrics(y, np.where(np.abs(b-y) < np.abs(a-y), b, a)), oracle["metrics"])
    behavior = pd.read_csv(directory/"gate-behavior.csv")
    assert len(behavior) == 20
    bins = np.digitize((a+b)/2, [18, 30, 45, 60])
    for method in METHODS:
        for index, row in enumerate(behavior.loc[behavior.method == method].itertuples()):
            mask = bins == index
            assert row.n == mask.sum()
            if mask.any(): same(row.mean_dual_weight, all_weights[method][mask].mean())
            else: assert pd.isna(row.mean_dual_weight)
    _, groups = np.unique(frame.group_id.astype(str), return_inverse=True)
    counts = np.bincount(groups)
    draws = np.random.default_rng(20260903).integers(0, len(counts), (1000, len(counts)))
    bootstrap = pd.read_csv(directory/"paired-bootstrap.csv")
    assert list(zip(bootstrap.candidate, bootstrap.reference)) == COMPARISONS
    for row in bootstrap.itertuples():
        delta = np.abs(expected[row.candidate]-y)-np.abs(expected[row.reference]-y)
        totals = np.bincount(groups, weights=delta)
        ci = np.quantile(totals[draws].sum(axis=1)/counts[draws].sum(axis=1), [.025, .975])
        same(row.mae_difference, delta.mean())
        same([row.conditional_ci95_low, row.conditional_ci95_high], ci)
        assert row.resampled_groups == 341 and row.bootstrap_draws == 1000
        assert row.role == ("primary" if (row.candidate, row.reference) == PRIMARY else "secondary")
        assert not row.multiplicity_adjusted
    primary = bootstrap.loc[bootstrap.role == "primary"].iloc[0]
    assert primary.candidate == result["primary_comparison"]["candidate"] and primary.reference == result["primary_comparison"]["reference"]
    same(primary.mae_difference, result["primary_comparison"]["mae_difference"])
    configure_storage()
    import wandb
    api = wandb.Api(api_key=Path(".secrets/wandb-api-key").read_text().strip(), timeout=30)
    prefix = "orieabyanm-brawijaya-university/orie-dental-age-estimation"
    cloud = {r["run_id"]: api.run(f"{prefix}/{r['run_id']}").state for r in [bundle, *records.values()]}
    assert all(value == "finished" for value in cloud.values())
    report = {"verified_at": utc_now(), "all_passed": True, "run_id": result["run_id"], "wandb_url": result["wandb_url"],
        "clean_source_commit": provenance["git"]["commit"], "source_sha256": spec["source_sha256"],
        "manifest_sha256": spec["manifest_sha256"], "meta_assignment_sha256": spec["meta_assignment_sha256"],
        "images": 345, "groups": 341, "independent_refits": checks, "new_bundle_payloads": bundle["restored_payloads"],
        "parent_payloads": sum(r["restored_payloads"] for r in records.values()), "all_cloud_states": cloud,
        "all_metric_tables_and_15_conditional_comparisons_match": True, "no_image_training_or_new_seed": True}
    write_json(output, report)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
