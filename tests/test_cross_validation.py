import numpy as np
import pandas as pd
import pytest

from dental_age.cross_validation import combine_predictions, named_metrics, validate_predictions
from dental_age.metrics import age_bins


def cohort():
    ages = np.array([8., 12., 20., 35., 50., 65., 24., 27., 42., 56.])
    return pd.DataFrame({"sample_id": [f"sample-{i}" for i in range(10)],
        "source": ["a", "b"] * 5, "age_years": ages, "age_bin": age_bins(ages),
        "group_id": [f"group-{i}" for i in range(10)], "cv_fold": list(range(5)) * 2})


def predictions(frame, fold):
    return frame.loc[frame.cv_fold == fold].assign(prediction=lambda x: x.age_years + 2).copy()


def test_oof_preserves_manifest_order_and_uses_only_other_folds_for_dummy():
    frame = cohort()
    parts = [validate_predictions(predictions(frame, fold).iloc[::-1], fold, frame) for fold in range(5)]
    combined = combine_predictions(parts[::-1], frame)
    assert combined.sample_id.tolist() == frame.sample_id.tolist()
    assert named_metrics(combined.age_years, combined.prediction)["mae"] == 2
    for fold in range(5):
        assert (combined.loc[combined.cv_fold == fold, "dummy_prediction"] == frame.loc[frame.cv_fold != fold, "age_years"].median()).all()


@pytest.mark.parametrize("change", ["missing", "duplicate", "extra", "age", "source", "bin", "fold", "nonfinite"])
def test_validation_rejects_broken_coverage_or_labels(change):
    frame = cohort()
    part = predictions(frame, 0)
    if change == "missing":
        part = part.iloc[:1]
    elif change == "duplicate":
        part = pd.concat([part.iloc[:1], part.iloc[:1]])
    elif change == "extra":
        part.iloc[0, part.columns.get_loc("sample_id")] = "holdout-image"
    elif change == "age":
        part.iloc[0, part.columns.get_loc("age_years")] += 1
    elif change == "source":
        part.iloc[0, part.columns.get_loc("source")] = "changed"
    elif change == "bin":
        part["age_bin"] = "30–45"
    elif change == "fold":
        part["cv_fold"] = 4
    elif change == "nonfinite":
        part["prediction"] = np.nan
    with pytest.raises(ValueError):
        validate_predictions(part, 0, frame)


def test_group_leakage_is_rejected_before_aggregation():
    frame = cohort()
    frame.loc[1, "group_id"] = frame.loc[0, "group_id"]
    with pytest.raises(ValueError, match="group spans"):
        validate_predictions(predictions(frame, 0), 0, frame)


def test_partial_or_duplicate_oof_is_rejected():
    frame = cohort()
    parts = [validate_predictions(predictions(frame, fold), fold, frame) for fold in range(5)]
    with pytest.raises(ValueError, match="exactly once"):
        combine_predictions(parts[:4], frame)
    with pytest.raises(ValueError, match="exactly once"):
        combine_predictions(parts + parts[:1], frame)


def test_tail_definitions_are_explicit_and_different():
    y = np.array([20., 35., 50., 65.])
    result = named_metrics(y, y + [1, 3, 5, 9])
    assert result["tail_45plus_macro_mae"] == 7
    assert result["historical_tail_30plus_macro_mae"] == pytest.approx(17/3)
    assert "adult_tail_macro_mae" not in result
