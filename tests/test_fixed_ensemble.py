import copy
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import yaml

import dental_age.fixed_ensemble as ensemble
from dental_age.metrics import age_bins
from dental_age.provenance import file_hash


def cohort():
    ages = np.array([8., 12., 20., 35., 50., 65., 24., 27., 42., 56.])
    return pd.DataFrame({"sample_id": [f"synthetic-{i}" for i in range(10)], "age_years": ages,
                         "source": ["a", "b"] * 5, "age_bin": age_bins(ages),
                         "group_id": [f"g{i}" for i in range(10)], "cv_fold": list(range(5)) * 2})


def test_fixed_blend_is_float64_symmetric_label_free_and_has_no_implicit_clipping():
    a, b = np.array([-4., 80., 25.], dtype=np.float32), np.array([-2., 100., 27.], dtype=np.float32)
    values = ensemble.fixed_blend(a, b)
    assert values.dtype == np.float64
    assert np.array_equal(values, [-3., 90., 26.])
    assert np.array_equal(values, ensemble.fixed_blend(b, a))


@pytest.mark.parametrize("a,b", [([], []), ([1.], [1., 2.]), ([np.nan], [1.]), ([[1.]], [[2.]])])
def test_fixed_blend_rejects_bad_shapes_and_nonfinite_values(a, b):
    with pytest.raises(ValueError):
        ensemble.fixed_blend(a, b)


def test_oof_alignment_uses_ids_and_rejects_group_tampering():
    manifest = cohort()
    frame = manifest.assign(prediction=manifest.age_years + 1).iloc[::-1].copy()
    aligned = ensemble.align_oof(frame, manifest)
    assert aligned.sample_id.tolist() == manifest.sample_id.tolist()
    assert np.array_equal(aligned.prediction, manifest.age_years + 1)
    frame.iloc[0, frame.columns.get_loc("group_id")] = "wrong-group"
    with pytest.raises(ValueError, match="group identities"):
        ensemble.align_oof(frame, manifest)


def test_averaging_can_beat_hard_selection_oracle_and_oracle_never_enters_deployable_outputs():
    manifest = cohort()
    truth = manifest.age_years.to_numpy()
    predictions = {ensemble.MODELS[0]: truth + 2, ensemble.MODELS[1]: truth - 2}
    result = ensemble.analyze(manifest, predictions, draws=30)
    assert result["metrics"][ensemble.BLEND]["mae"] == 0
    assert result["oracle"]["metrics"]["mae"] == 2
    assert result["oracle"]["deployable"] is False
    assert result["oracle"]["fixed_blend_minus_oracle_mae"] == -2
    assert set(result["metrics"]) == {*ensemble.MODELS, ensemble.BLEND}
    assert not any("oracle" in name for name in result["predictions"].columns)
    assert sum(result["complementarity"][name] for name in ["dinov3_win_fraction", "imagenet_win_fraction", "exact_tie_fraction"]) == 1
    assert all(row["mae_difference"] == -2 for row in result["bootstrap"])


def test_truth_changes_only_diagnostics_not_fixed_predictions():
    first = cohort()
    second = first.copy()
    second["age_years"] = first.age_years.iloc[::-1].to_numpy()
    second["age_bin"] = age_bins(second.age_years)
    predictions = {ensemble.MODELS[0]: first.age_years.to_numpy() + 2,
                   ensemble.MODELS[1]: first.age_years.to_numpy() - 1}
    a = ensemble.analyze(first, predictions, draws=30)
    b = ensemble.analyze(second, predictions, draws=30)
    assert np.array_equal(a["predictions"][f"prediction_{ensemble.BLEND}"], b["predictions"][f"prediction_{ensemble.BLEND}"])
    assert a["metrics"][ensemble.BLEND]["mae"] != b["metrics"][ensemble.BLEND]["mae"]


def test_disagreement_quantiles_keep_ties_together_and_constant_input_is_one_bin():
    values = np.array([0., 0., 0., 1., 1., 1., 2., 2., 3., 3.])
    bins = ensemble.disagreement_bins(values)
    for value in np.unique(values):
        assert len(np.unique(bins[values == value])) == 1
    assert len(bins) == len(values)
    assert np.array_equal(ensemble.disagreement_bins(np.ones(10)), np.zeros(10))
    assert ensemble.safe_correlation(np.ones(5), np.arange(5)) is None


@pytest.mark.parametrize("change", ["weights", "seed", "fit", "extra-model", "source"])
def test_frozen_analysis_guard_rejects_unauthorized_weight_fitting_or_source_changes(tmp_path, monkeypatch, change):
    config = yaml.safe_load(Path("configs/stage08a-fixed.yaml").read_text())
    for field in ["parent_cv", "parent_verification", "historical_reference"]:
        p = tmp_path / field
        p.write_text("{}")
        config[field], config[f"{field}_sha256"] = str(p), file_hash(p)
    source = tmp_path / "source.py"
    source.write_text("original")
    config["source_sha256"] = {str(source): file_hash(source)}
    parent = {"output": "runs/convnext-lr-fivefold-v1"}
    monkeypatch.setattr(ensemble, "verify_cv", lambda _: (parent, {}, {}))
    if change == "weights": config["weights"] = [.6, .4]
    elif change == "seed": config["seed"] += 1
    elif change == "fit": config["fit_parameters"] = True
    elif change == "extra-model": config["models"].append("efficientnet")
    else: source.write_text("changed")
    p = tmp_path / "spec.yaml"
    p.write_text(yaml.safe_dump(config))
    with pytest.raises(ValueError, match="50/50|source changed"):
        ensemble.verify_spec(p)
