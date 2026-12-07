import numpy as np
import pytest

from dental_age.metrics import age_bins, regression_metrics


def test_bins_are_left_closed_at_boundaries():
    assert list(age_bins(np.array([9.9,10,18,30,45,60]))) == ["0–10","10–18","18–30","30–45","45–60","60+"]


def test_macro_weights_observed_bins_equally_and_tail_is_macro():
    y = np.array([20,21,22,50,65])
    p = y + [1,1,1,3,9]
    result = regression_metrics(y,p)
    assert result["mae"] == 3.0
    assert result["macro_mae"] == pytest.approx(13/3)
    assert result["adult_tail_macro_mae"] == 6
    assert result["bias"] == 3


def test_metrics_reject_nonfinite_predictions():
    with pytest.raises(ValueError,match="Non-finite"):
        regression_metrics([1,2],[1,np.nan])


def test_single_sample_r2_and_absent_tail_are_missing():
    result = regression_metrics([20],[21])
    assert result["r2"] is None
    assert result["adult_tail_macro_mae"] is None

