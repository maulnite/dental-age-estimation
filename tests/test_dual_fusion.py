"""08F direct-label exclusion, predicted routing, portable rules and bounded grids."""
import json
from pathlib import Path
import importlib.util
import os
from unittest.mock import patch

import numpy as np
import pandas as pd
import pytest
import yaml

from dental_age import dual_fusion as fusion
from dental_age.metrics import age_bins


def cohort():
    rng = np.random.default_rng(fusion.SEED)
    y = np.tile([7., 14., 24., 38., 53., 68.], 10)+rng.normal(0, .2, 60)
    frame = pd.DataFrame({"sample_id": [f"synthetic_{i}" for i in range(60)], "age_years": y,
        "source": ["fkg_ub", "iium"]*30, "age_bin": np.asarray(age_bins(y).astype(object)),
        "group_id": [f"group_{i//2}" for i in range(60)], "cv_fold": [(i//2)%5 for i in range(60)]})
    return frame, y+rng.normal(0, 3, 60), y+rng.normal(0, 3, 60)


def test_prediction_only_features_and_original_notebook_sign():
    x = fusion.features([10., 30.], [14., 26.])
    np.testing.assert_array_equal(x, [[10, 14, 12, 4, 4], [30, 26, 28, -4, 4]])
    assert fusion.frozen_parameters()["classifier"]["random_state"] == 20260903
    assert fusion.frozen_parameters()["classifier"]["class_weight"] == "balanced"


@pytest.mark.parametrize("bad", [[], [[1., 2.]], [np.nan, 1.], [np.inf, 1.], [1., 2., 3.]])
def test_features_reject_invalid_prediction_inputs(bad):
    with pytest.raises(ValueError): fusion.features([1., 2.], bad)


def test_grids_and_candidate_order_are_frozen():
    assert len(fusion.GRID) == 1001 and fusion.GRID[0] == 0 and fusion.GRID[-1] == 1
    candidates = fusion.sigmoid_candidates()
    assert len(candidates) == 2880
    assert candidates[0] == {"threshold": 30, "temperature": 2., "min_weight": 0., "max_weight": .5}
    assert candidates[-1] == {"threshold": 60, "temperature": 20., "min_weight": .45, "max_weight": 1.}


@pytest.mark.parametrize("method", [fusion.CONSTANT, fusion.SIGMOID])
def test_exact_ties_select_the_first_declared_candidate(method):
    zeros = np.zeros(24)
    state, detail = fusion.fit_rule(method, zeros, zeros, zeros)
    search = detail["global_search"] if method == fusion.CONSTANT else detail["search"]
    assert search["grid_index"] == 0 and search["exact_minimum_ties"] == search["candidate_count"]
    if method == fusion.CONSTANT: assert state["dual_weight"] == 0
    else: assert state["parameters"] == fusion.sigmoid_candidates()[0]


def test_constant_rule_recovers_an_interior_optimum():
    g = np.linspace(8, 70, 60)
    d = g+10
    state, _ = fusion.fit_rule(fusion.CONSTANT, g, d, .37*d+.63*g)
    assert state["dual_weight"] == pytest.approx(.37)


def test_piecewise_sparse_bins_fall_back_and_shrink_to_train_global_weight():
    g = np.r_[np.full(50, 8.), np.full(10, 25.)]
    d = g+4
    y = g+np.r_[np.full(50, 1.), np.full(10, 3.)]
    state, detail = fusion.fit_rule(fusion.PIECEWISE, g, d, y)
    assert len(state["bin_weights"]) == 5 and detail["bins"][1]["n_meta_train"] == 10
    for row in detail["bins"]:
        n = row["n_meta_train"]
        assert row["final_weight"] == pytest.approx(n/(n+100)*row["raw_weight"]+100/(n+100)*state["dual_weight"])
        if n < 20: assert row["search"] is None and row["raw_weight"] == state["dual_weight"]


def test_predicted_boundaries_route_to_the_right_bin():
    proxy = np.array([17.9, 18., 30., 45., 60.])
    state = {"method": fusion.PIECEWISE, "bin_weights": [.1, .2, .3, .4, .5]}
    _, weights = fusion.predict_rule(state, proxy-1, proxy+1)
    np.testing.assert_array_equal(weights, state["bin_weights"])


@pytest.mark.parametrize("dual_wins", [False, True])
def test_logistic_tie_and_single_class_fallback(dual_wins):
    y = np.arange(10., 30.)
    g, d = y+1, y if dual_wins else y-1
    state, detail = fusion.fit_rule(fusion.LOGISTIC, g, d, y)
    assert state["constant_probability"] == float(dual_wins) and detail["single_class_fallback"]
    prediction, weight = fusion.predict_rule(state, g, d)
    np.testing.assert_array_equal(weight, float(dual_wins))
    np.testing.assert_array_equal(prediction, d if dual_wins else g)


@pytest.mark.parametrize("method", fusion.METHODS)
def test_cross_fitter_excludes_direct_held_labels_and_json_rules_replay(method, monkeypatch):
    frame, g, d = cohort()
    original_fit = fusion.fit_rule
    monkeypatch.setattr(fusion, "METHODS", [method])
    received = []
    def guarded(name, a, b, target):
        fold = len(received)
        train = frame.cv_fold.to_numpy() != fold
        np.testing.assert_array_equal(target, frame.age_years.to_numpy()[train])
        np.testing.assert_array_equal(a, g[train])
        received.append(fold)
        return original_fit(name, a, b, target)
    monkeypatch.setattr(fusion, "fit_rule", guarded)
    predictions, weights, states, details, splits = fusion.cross_fit(frame, g, d)
    assert received == list(range(5)) and len(states) == len(details) == len(splits) == 5
    monkeypatch.setattr(fusion, "fit_rule", original_fit)
    for key, state in json.loads(json.dumps(states)).items():
        fold = int(key.split("/fold_")[1])
        held = frame.cv_fold.to_numpy() == fold
        replay, replay_weight = fusion.predict_rule(state, g[held], d[held])
        np.testing.assert_allclose(replay, predictions[method][held], atol=1e-12, rtol=0)
        np.testing.assert_array_equal(replay_weight, weights[method][held])
        if method == fusion.LOGISTIC and "scaler_mean" in state:
            np.testing.assert_allclose(state["scaler_mean"], fusion.features(g[~held], d[~held]).mean(axis=0))
    # Perturb only the scored fold, preserving a valid true-age-bin label.
    changed = frame.copy()
    changed.loc[changed.cv_fold == 2, "age_years"] = 120.
    changed["age_bin"] = np.asarray(age_bins(changed.age_years).astype(object))
    perturbed, _, _, _, _ = fusion.cross_fit(changed, g, d)
    held = frame.cv_fold.to_numpy() == 2
    np.testing.assert_array_equal(perturbed[method][held], predictions[method][held])


@pytest.mark.parametrize("change", ["duplicate", "group", "agebin", "nan", "missing-fold"])
def test_cross_fitter_rejects_invalid_cohort(change):
    frame, g, d = cohort()
    if change == "duplicate": frame.loc[1, "sample_id"] = frame.loc[0, "sample_id"]
    elif change == "group": frame.loc[2, "group_id"] = frame.loc[0, "group_id"]
    elif change == "agebin": frame.loc[0, "age_bin"] = "60+"
    elif change == "nan": frame.loc[0, "age_years"] = np.nan
    else: frame.loc[frame.cv_fold == 4, "cv_fold"] = 3
    with pytest.raises(ValueError): fusion.cross_fit(frame, g, d)


def test_analysis_exports_all_rules_comparisons_and_separate_oracles():
    frame, g, d = cohort()
    historical_w = 1/(1+np.exp(-np.clip(((g+d)/2-45)/2, -30, 30)))
    controls = {fusion.GLOBAL: g, fusion.DUAL: d, fusion.FIXED: (g+d)/2,
        fusion.HISTORICAL: (1-historical_w)*g+historical_w*d}
    analysis = fusion.analyze(frame, controls)
    assert len(analysis["states"]) == 20 and len(analysis["folds"]) == 40 and len(analysis["subgroups"]) == 64
    assert [(r["candidate"], r["reference"]) for r in analysis["bootstrap"]] == fusion.COMPARISONS
    assert sum(r["role"] == "primary" for r in analysis["bootstrap"]) == 1
    assert analysis["oracle"]["scope"] == "label_informed_diagnostic_only_never_deployable"
    assert len(analysis["metrics"]) == 8 and not any("oracle" in name for name in analysis["metrics"])
    frame = analysis["predictions"]
    for method in fusion.METHODS:
        assert frame[f"dual_weight_{method}"].between(0, 1).all()


@pytest.mark.parametrize("method", fusion.METHODS)
def test_independent_scalar_refit_matches_production_and_export(method, tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(Path("scripts").resolve()))
    module_spec = importlib.util.spec_from_file_location("verify_dual_fusion_test", "scripts/verify_dual_fusion.py")
    verifier = importlib.util.module_from_spec(module_spec)
    with patch.dict(os.environ): module_spec.loader.exec_module(verifier)
    frame, g, d = cohort()
    held = frame.cv_fold.to_numpy() == 1
    state, details = fusion.fit_rule(method, g[~held], d[~held], frame.loc[~held, "age_years"])
    prediction, weights = fusion.predict_rule(state, g[held], d[held])
    expected, expected_weights, refit, record = verifier.independent_fit(method, g[~held], d[~held],
        frame.loc[~held, "age_years"].to_numpy(), g[held], d[held], fusion.frozen_parameters())
    np.testing.assert_allclose(prediction, expected, atol=1e-12, rtol=0)
    np.testing.assert_allclose(weights, expected_weights, atol=1e-12, rtol=0)
    for key, value in refit.items():
        if key == "parameters": assert state[key] == value
        else: np.testing.assert_allclose(state[key], value, atol=1e-12, rtol=0)
    if method in [fusion.CONSTANT, fusion.PIECEWISE]: verifier.compare_search(details["global_search"], record["global_search"])
    elif method == fusion.SIGMOID: verifier.compare_search(details["search"], record["search"])


@pytest.mark.parametrize("key,value", [("seed", 7), ("full_oof_refit", True), ("bootstrap_draws", 10000), ("meta_rule_fits", 25)])
def test_policy_rejects_unplanned_seed_fit_or_budget(tmp_path, key, value):
    spec = fusion.load_config("configs/stage08f-fusion.yaml")
    spec[key] = value
    path = tmp_path/"changed.yaml"
    path.write_text(yaml.safe_dump(spec))
    with pytest.raises(ValueError, match="frozen four-method"):
        fusion.verify_spec(str(path))
