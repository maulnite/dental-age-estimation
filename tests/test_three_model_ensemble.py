from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import yaml

import dental_age.three_model_ensemble as ensemble
from dental_age.metrics import age_bins
from dental_age.provenance import file_hash


def cohort():
    y = np.tile([8., 12., 20., 35., 50., 65.], 5)
    return pd.DataFrame({"sample_id": [f"s{i}" for i in range(30)], "age_years": y,
                         "source": ["a", "b"]*15, "age_bin": age_bins(y),
                         "group_id": [f"g{i}" for i in range(30)], "cv_fold": np.repeat(np.arange(5), 6)})


def test_simplex_contains_all_vertices_and_exactly_21_two_model_candidates():
    grid = ensemble.simplex_grid()
    assert grid.shape == (231, 3) and len(np.unique(grid, axis=0)) == 231
    assert (grid >= 0).all() and np.allclose(grid.sum(axis=1), 1., atol=1e-15, rtol=0)
    assert (grid[:, 2] == 0).sum() == 21
    for endpoint in np.eye(3):
        assert (grid == endpoint).all(axis=1).any()


def test_held_age_changes_cannot_change_that_folds_search_or_predictions():
    frame = cohort()
    y = frame.age_years.to_numpy()
    bases = dict(zip(ensemble.MODELS_THREE, [y+2, y-1, y+4]))
    bases[ensemble.MODELS_THREE[0]][frame.cv_fold == 2] += 40
    a, wa, ca, _ = ensemble.cross_fit(frame, bases)
    changed = frame.copy()
    changed.loc[changed.cv_fold == 2, "age_years"] = 100.
    changed["age_bin"] = age_bins(changed.age_years)
    b, wb, cb, _ = ensemble.cross_fit(changed, bases)
    assert [r for r in wa if r["held_fold"] == 2] == [r for r in wb if r["held_fold"] == 2]
    pd.testing.assert_frame_equal(ca.loc[ca.held_fold == 2], cb.loc[cb.held_fold == 2])
    for method in ensemble.METHODS:
        assert np.array_equal(a[method][frame.cv_fold == 2], b[method][frame.cv_fold == 2])
    assert any(x["grid_index"] != z["grid_index"] for x, z in zip(wa, wb) if x["held_fold"] != 2)


def test_perfect_third_model_can_be_selected_and_matched_boundary_stays_two_model(tmp_path):
    frame = cohort()
    y = frame.age_years.to_numpy()
    bases = dict(zip(ensemble.MODELS_THREE, [y-3., y-2., y]))
    values, weights, curves, splits = ensemble.cross_fit(frame, bases)
    assert np.array_equal(values[ensemble.THREE], y)
    assert np.array_equal(values[ensemble.TWO], y-2.)
    assert len(curves) == 1155 and len(weights) == 10 and len(splits) == 5
    path = tmp_path / "weights.csv"
    pd.DataFrame(weights).to_csv(path, index=False)
    for row in pd.read_csv(path).itertuples():
        mask = frame.cv_fold == row.held_fold
        expected = sum(w*bases[m][mask] for w, m in zip([row.weight_dinov3, row.weight_imagenet, row.weight_efficientnet], ensemble.MODELS_THREE))
        assert np.allclose(values[row.method][mask], expected, atol=1e-12, rtol=0)
        if row.method == ensemble.TWO:
            assert row.weight_efficientnet == 0 and row.candidate_count == 21
        else:
            assert row.weight_efficientnet == 1 and row.candidate_count == 231


def test_exact_ties_follow_frozen_grid_order_without_clipping():
    frame = cohort()
    bases = {m: np.zeros(len(frame)) for m in ensemble.MODELS_THREE}
    values, rows, _, _ = ensemble.cross_fit(frame, bases)
    for row in rows:
        if row["method"] == ensemble.THREE:
            assert row["grid_index"] == 0 and row["exact_minimum_ties"] == 231
        else:
            assert row["weight_dinov3"] == 0 and row["weight_efficientnet"] == 0
            assert row["exact_minimum_ties"] == 21
    bases = {m: np.full(len(frame), -10.) for m in ensemble.MODELS_THREE}
    values, _, _, _ = ensemble.cross_fit(frame, bases)
    assert all((values[method] < 0).all() for method in ensemble.METHODS)


def test_analysis_keeps_all_controls_and_predeclared_primary_comparison():
    frame = cohort()
    y = frame.age_years.to_numpy()
    bases = dict(zip(ensemble.MODELS_THREE, [y+1., y-2., y+3.]))
    controls = {ensemble.BLEND: y-.5, "cf_mae": y+.1, "cf_composite": y+.2}
    result = ensemble.analyze(frame, bases, controls, draws=20)
    assert len(result["metrics"]) == 8 and len(result["folds"]) == 40
    assert len(result["bootstrap"]) == 4
    assert result["bootstrap"][0]["reference"] == ensemble.TWO
    assert result["bootstrap"][0]["role"] == "primary"
    assert set(result["metrics"]) == {*bases, *controls, *ensemble.METHODS}


@pytest.mark.parametrize("change", ["duplicate", "group", "age", "missing-model", "nan", "shape"])
def test_invalid_membership_and_prediction_inputs_are_rejected(change):
    frame = cohort()
    bases = {m: frame.age_years.to_numpy().copy() for m in ensemble.MODELS_THREE}
    if change == "duplicate": frame.loc[1, "sample_id"] = frame.loc[0, "sample_id"]
    elif change == "group": frame.loc[8, "group_id"] = frame.loc[0, "group_id"]
    elif change == "age": frame.loc[0, "age_years"] = 66.
    elif change == "missing-model": bases.pop(ensemble.EFF)
    elif change == "nan": bases[ensemble.EFF][0] = np.nan
    else: bases[ensemble.EFF] = bases[ensemble.EFF][:-1]
    with pytest.raises(ValueError):
        ensemble.cross_fit(frame, bases)


@pytest.mark.parametrize("change", ["seed", "grid", "objective", "primary", "source"])
def test_frozen_guard_rejects_unplanned_scientific_changes(tmp_path, monkeypatch, change):
    spec = yaml.safe_load(Path("configs/stage08a-three-model.yaml").read_text())
    for field in ["parent_crossfit", "parent_verification", "baseline_reuse", "baseline_source_proof", "historical_reference"]:
        p = tmp_path / field
        p.write_text("{}")
        spec[field], spec[field+"_sha256"] = str(p), file_hash(p)
    source = tmp_path / "source.py"
    source.write_text("original")
    spec["source_sha256"] = {str(source): file_hash(source)}
    monkeypatch.setattr(ensemble, "verify_two", lambda _: ({"manifest_sha256": spec["manifest_sha256"]}, {}))
    if change == "seed": spec["seed"] += 1
    elif change == "grid": spec["simplex_denominator"] = 100
    elif change == "objective": spec["objective"] = "composite"
    elif change == "primary": spec["primary_comparison"][1] = ensemble.BLEND
    else: source.write_text("changed")
    p = tmp_path / "spec.yaml"
    p.write_text(yaml.safe_dump(spec))
    with pytest.raises(ValueError):
        ensemble.verify_spec(p)
