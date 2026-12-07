"""Continuous age metrics; macro metrics average only observed age bins."""
import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

AGE_BINS = [0, 10, 18, 30, 45, 60, np.inf]
AGE_LABELS = ["0–10", "10–18", "18–30", "30–45", "45–60", "60+"]


def age_bins(values):
    return pd.cut(values, bins=AGE_BINS, labels=AGE_LABELS, include_lowest=True, right=False)


def regression_metrics(y, prediction):
    y, p = np.asarray(y, dtype=float), np.asarray(prediction, dtype=float)
    if y.ndim != 1 or y.shape != p.shape or not len(y):
        raise ValueError("Expected equal nonempty one-dimensional arrays")
    if not np.isfinite(y).all() or not np.isfinite(p).all():
        raise ValueError("Non-finite target or prediction")
    errors = p - y
    frame = pd.DataFrame({"age_bin": age_bins(y), "ae": np.abs(errors)})
    per_bin = frame.groupby("age_bin", observed=True)["ae"].mean()
    tail = per_bin.loc[per_bin.index.isin(["45–60", "60+"])]
    result = {
        "mae": float(mean_absolute_error(y, p)),
        "rmse": float(np.sqrt(mean_squared_error(y, p))),
        "r2": float(r2_score(y, p)) if len(y) > 1 and np.std(y) > 0 else None,
        "bias": float(errors.mean()), "macro_mae": float(per_bin.mean()),
        "adult_tail_macro_mae": float(tail.mean()) if len(tail) else None,
        "prediction_std": float(p.std()), "n": len(y),
    }
    result.update({f"within_{t}y": float((np.abs(errors) <= t).mean()) for t in [1, 2, 5]})
    return result


def subgroup_metrics(frame):
    records = []
    for column in ["source", "age_bin"]:
        for key, part in frame.groupby(column, observed=True):
            records.append({"group": column, "value": str(key),
                            **regression_metrics(part.age_years, part.prediction)})
    return records

