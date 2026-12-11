"""Grouped membership, train-only rule fitting, bounded routing and serialization."""
import json

import numpy as np
import pandas as pd
import pytest

from dental_age.expert_gating import (METHODS, candidates, cross_fit, fit_rule,
    make_meta_folds, membership_hash, predict_rule, vectors)


def cohort():
    n = 120
    return pd.DataFrame({"sample_id": [f"synthetic_{i}" for i in range(n)],
        "group_id": [f"group_{i//2}" for i in range(n)], "cv_fold": 0,
        "source": ["fkg_ub" if (i//2)%2 else "iium" for i in range(n)],
        "age_bin": "18–30", "age_years": np.linspace(19, 29, n)})


def test_grouped_meta_split_is_complete_deterministic_and_no_resplitting_outer_fold():
    frame = cohort()
    assigned = make_meta_folds(frame)
    pd.testing.assert_frame_equal(assigned, make_meta_folds(frame))
    assert assigned.meta_fold.between(0, 4).all()
    assert assigned.groupby("group_id").meta_fold.nunique().eq(1).all()
    assert assigned.cv_fold.eq(0).all() and "meta_fold" not in frame
    changed = assigned.copy()
    changed.meta_fold = (changed.meta_fold+1)%5
    assert membership_hash(changed) != membership_hash(assigned)


@pytest.mark.parametrize("method,count", [(METHODS[0], 101), ("cf_sigmoid_gate", 744), ("cf_linear_gate", 273)])
def test_exact_ties_choose_first_declared_candidate(method, count):
    a = np.zeros(30)  # Zero gives exact floating-point ties for every candidate.
    state, details = fit_rule(method, a, a, a)
    assert details["grid_index"] == 0 and details["exact_minimum_ties"] == count
    assert state["parameters"] == candidates(method)[0]


def test_constant_weight_can_recover_an_interior_optimum():
    a = np.linspace(8, 60, 50)
    b = a+4
    y = .3*a+.7*b
    state, _ = fit_rule(METHODS[0], a, b, y)
    assert state["parameters"]["dual_weight"] == pytest.approx(.7)
    prediction, weights = predict_rule(state, a, b)
    np.testing.assert_allclose(prediction, y)
    assert ((weights >= 0) & (weights <= 1)).all()


def test_agebin_boundaries_use_prediction_mean_and_right_bin():
    mean = np.array([17.99, 18., 30., 45., 60.])
    state = {"method": "cf_agebin_gate", "bin_weights": [.1, .2, .3, .4, .5]}
    prediction, weights = predict_rule(state, mean-1, mean+1)
    np.testing.assert_allclose(weights, state["bin_weights"])
    np.testing.assert_allclose(prediction, mean-1+2*weights)


def test_small_and_empty_age_bins_fall_back_to_training_global_weight():
    a = np.concatenate([np.full(9, 10.), np.full(40, 35.)])
    b = a+2
    y = a+np.concatenate([np.full(9, 1.8), np.full(40, .4)])
    state, detail = fit_rule("cf_agebin_gate", a, b, y)
    assert detail["bins"][0]["n_meta_train"] == 9 and detail["bins"][0]["search"] is None
    assert state["bin_weights"][0] == pytest.approx(state["global_weight"])
    assert state["bin_weights"][4] == state["global_weight"]
    selected = detail["bins"][2]
    expected = (40*selected["raw_weight"]+60*state["global_weight"])/100
    assert state["bin_weights"][2] == pytest.approx(expected)


def test_held_label_perturbation_cannot_change_its_fitted_rule_or_prediction():
    frame = make_meta_folds(cohort())
    a = frame.age_years.to_numpy()-1
    b = frame.age_years.to_numpy()+2
    original = cross_fit(frame, a, b)
    changed = frame.copy()
    held = changed.meta_fold == 0
    changed.loc[held, "age_years"] += 1000
    perturbed = cross_fit(changed, a, b)
    for method in METHODS:
        assert original[2][f"{method}/fold_0"] == perturbed[2][f"{method}/fold_0"]
        np.testing.assert_array_equal(original[0][method][held], perturbed[0][method][held])


def test_group_overlap_is_rejected_before_any_gate_fit():
    frame = make_meta_folds(cohort())
    frame.loc[1, "meta_fold"] = (int(frame.loc[0, "meta_fold"])+1)%5
    with pytest.raises(ValueError, match="grouped"):
        cross_fit(frame, frame.age_years, frame.age_years)


def test_saved_json_rules_replay_all_twenty_meta_fits():
    frame = make_meta_folds(cohort())
    a, b = frame.age_years.to_numpy()-2, frame.age_years.to_numpy()+1
    predictions, weights, states, details, splits = cross_fit(frame, a, b)
    restored = json.loads(json.dumps(states, allow_nan=False))
    assert len(restored) == len(details) == 20 and len(splits) == 5
    for key, state in restored.items():
        method, fold = key.split("/fold_")
        held = frame.meta_fold.to_numpy() == int(fold)
        prediction, weight = predict_rule(state, a[held], b[held])
        np.testing.assert_array_equal(prediction, predictions[method][held])
        np.testing.assert_array_equal(weight, weights[method][held])


def test_sigmoid_can_exploit_synthetic_age_specialization_without_labels_at_inference():
    mean = np.linspace(8, 75, 200)
    a, b = mean-2, mean+2
    y = np.where(mean < 45, a, b)
    state, _ = fit_rule("cf_sigmoid_gate", a, b, y)
    constant, _ = fit_rule(METHODS[0], a, b, y)
    prediction, weight = predict_rule(state, a, b)
    reference, _ = predict_rule(constant, a, b)
    assert np.abs(prediction-y).mean() < np.abs(reference-y).mean()/2
    assert (np.diff(weight) >= 0).all()


@pytest.mark.parametrize("a,b,y", [([1, np.nan], [2, 3], [1, 2]), ([1], [2, 3], [1]), ([1], [2], [-1])])
def test_invalid_expert_or_target_arrays_fail(a, b, y):
    with pytest.raises(ValueError):
        vectors(a, b, y)
