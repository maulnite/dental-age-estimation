from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import yaml

import dental_age.crossfitted_ensemble as ensemble
from dental_age.metrics import age_bins
from dental_age.provenance import file_hash


def cohort():
    ages = np.tile([8., 12., 20., 35., 50., 65.], 5)
    return pd.DataFrame({"sample_id": [f"s{i}" for i in range(30)], "age_years": ages,
                         "source": ["a", "b"] * 15, "age_bin": age_bins(ages),
                         "group_id": [f"g{i}" for i in range(30)], "cv_fold": np.repeat(np.arange(5), 6)})


def test_grid_endpoints_composite_and_deterministic_exact_ties():
    y = np.array([5., 6., 7., 8., 9., 65.])
    a, b = y + [0., 0., 0., 0., 0., 10.], y + [3., 3., 3., 3., 3., 0.]
    curve = ensemble.weight_curve(y, a, b)
    assert len(curve) == 101
    assert ensemble.choose_weight(curve, "mae")["weight_dinov3"] == 1.
    assert ensemble.choose_weight(curve, "composite")["weight_dinov3"] == 0.
    assert np.allclose(curve.composite, .5 * curve.mae + .5 * curve.macro_mae)
    tied = ensemble.choose_weight(ensemble.weight_curve(np.zeros(4), np.zeros(4), np.zeros(4)), "mae")
    assert tied["weight_dinov3"] == 0 and tied["exact_minimum_ties"] == 101
    assert curve.iloc[0].mae == np.abs(b-y).mean()
    assert curve.iloc[-1].mae == np.abs(a-y).mean()


def test_held_labels_cannot_change_that_folds_weights_curves_or_predictions():
    manifest = cohort()
    y = manifest.age_years.to_numpy()
    bases = {ensemble.MODELS[0]: y + 2, ensemble.MODELS[1]: y - 1}
    bases[ensemble.MODELS[0]][manifest.cv_fold == 2] += 40
    bases[ensemble.MODELS[1]][manifest.cv_fold == 2] -= 40
    a, wa, ca, _ = ensemble.cross_fit(manifest, bases)
    changed = manifest.copy()
    held = manifest.cv_fold == 2
    changed.loc[held, "age_years"] = 100.
    changed["age_bin"] = age_bins(changed.age_years)
    b, wb, cb, _ = ensemble.cross_fit(changed, bases)
    assert [row for row in wa if row["held_fold"] == 2] == [row for row in wb if row["held_fold"] == 2]
    pd.testing.assert_frame_equal(ca.loc[ca.held_fold == 2], cb.loc[cb.held_fold == 2])
    for method in ensemble.METHODS:
        assert np.array_equal(a.loc[held, f"prediction_{method}"], b.loc[held, f"prediction_{method}"])
    # The perturbation is effective: those rows ARE training data for other folds.
    assert any(x["weight_dinov3"] != z["weight_dinov3"] for x, z in zip(wa, wb) if x["held_fold"] != 2)


def test_serialized_weights_reconstruct_all_predictions_and_all_folds_are_retained(tmp_path):
    manifest = cohort()
    y = manifest.age_years.to_numpy()
    bases = {ensemble.MODELS[0]: y - 3.25, ensemble.MODELS[1]: y + 8.75}
    result = ensemble.analyze(manifest, bases, draws=15)
    path = tmp_path / "weights.csv"
    pd.DataFrame(result["weights"]).to_csv(path, index=False)
    rows = pd.read_csv(path)
    assert len(rows) == 10 and len(result["curves"]) == 505
    assert len(result["folds"]) == 25 and len(result["bootstrap"]) == 6
    for row in rows.itertuples():
        mask = manifest.cv_fold == row.held_fold
        expected = row.weight_dinov3 * bases[ensemble.MODELS[0]][mask] + row.weight_imagenet * bases[ensemble.MODELS[1]][mask]
        assert np.allclose(result["predictions"].loc[mask, f"prediction_{row.method}"], expected, atol=1e-12, rtol=0)
    assert [r["role"] for r in result["bootstrap"]].count("primary") == 1
    assert result["bootstrap"][0]["reference"] == ensemble.BLEND


@pytest.mark.parametrize("change", ["duplicate", "group-overlap", "missing-fold", "wrong-bin", "extra-model", "nan-prediction"])
def test_cross_fit_rejects_invalid_cohorts_and_predictions(change):
    manifest = cohort()
    bases = {model: manifest.age_years.to_numpy().copy() for model in ensemble.MODELS}
    if change == "duplicate": manifest.loc[1, "sample_id"] = manifest.loc[0, "sample_id"]
    elif change == "group-overlap": manifest.loc[7, "group_id"] = manifest.loc[0, "group_id"]
    elif change == "missing-fold": manifest["cv_fold"] = manifest.cv_fold.replace(4, 3)
    elif change == "wrong-bin": manifest.loc[0, "age_years"] = 70.
    elif change == "extra-model": bases["third-model"] = bases[ensemble.MODELS[0]]
    else: bases[ensemble.MODELS[0]][0] = np.nan
    with pytest.raises(ValueError):
        ensemble.cross_fit(manifest, bases)


@pytest.mark.parametrize("change", ["grid", "seed", "tie", "objective", "comparison", "source"])
def test_frozen_guard_rejects_search_or_input_expansion(tmp_path, monkeypatch, change):
    spec = yaml.safe_load(Path("configs/stage08a-crossfit.yaml").read_text())
    fixed = yaml.safe_load(Path("configs/stage08a-fixed.yaml").read_text())
    for field in ("parent_fixed", "parent_verification"):
        path = tmp_path / field
        path.write_text("{}")
        spec[field], spec[f"{field}_sha256"] = str(path), file_hash(path)
    source = tmp_path / "source.py"
    source.write_text("original")
    spec["source_sha256"] = {str(source): file_hash(source)}
    monkeypatch.setattr(ensemble, "verify_fixed", lambda _: (fixed, {}))
    if change == "grid": spec["grid"]["points"] = 201
    elif change == "seed": spec["seed"] += 1
    elif change == "tie": spec["tie_rule"] = "closest-to-half"
    elif change == "objective": spec["composite_coefficients"] = [.4, .6]
    elif change == "comparison": spec["primary_comparison"][1] = ensemble.MODELS[1]
    else: source.write_text("changed")
    path = tmp_path / "spec.yaml"
    path.write_text(yaml.safe_dump(spec))
    with pytest.raises(ValueError):
        ensemble.verify_spec(path)
