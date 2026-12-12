"""Source isolation, label-access boundaries, stopping and independent paired intervals."""
import ast
import contextlib
import importlib.util
import inspect
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch
from torch import nn

from dental_age.cross_site import (DIRECTIONS, METADATA, advance_selection, evaluation_report, partitions,
    resolved_config, source_standardization, split_audit, target_comparison, verify_spec)
from dental_age.metrics import age_bins


def synthetic():
    ages = np.tile([6., 14., 24., 36., 51., 67.], 20)
    return pd.DataFrame({"sample_id": [f"example{i}" for i in range(len(ages))], "source": np.repeat(["fkg_ub", "iium"], len(ages)//2),
        "age_years": ages, "age_bin": age_bins(ages).astype(str), "group_id": [f"group{i}" for i in range(len(ages))],
        "cv_fold": np.tile(np.repeat([0, 1], 6), 10), "role": "development", "outer_fold": 1})


@pytest.mark.parametrize("direction", list(DIRECTIONS))
def test_source_target_roles_and_target_label_perturbation_do_not_change_training(direction):
    frame = synthetic()
    train, val, target = partitions(frame, direction)
    a = source_standardization(train)
    changed = frame.copy()
    changed.loc[changed.source == DIRECTIONS[direction][1], "age_years"] += 1000
    train2, val2, target2 = partitions(changed, direction)
    pd.testing.assert_frame_equal(train, train2)
    pd.testing.assert_frame_equal(val, val2)
    assert a == source_standardization(train2)
    assert not np.array_equal(target.age_years, target2.age_years)
    assert train.source.eq(DIRECTIONS[direction][0]).all() and train.cv_fold.ne(0).all()
    assert target.source.eq(DIRECTIONS[direction][1]).all() and target.cv_fold.eq(0).all()


@pytest.mark.parametrize("corruption", ["holdout", "role", "group", "duplicate", "unknown_site", "empty"])
def test_invalid_membership_or_leakage_fails_closed(corruption):
    f = synthetic()
    if corruption == "holdout": f.loc[0, "outer_fold"] = 0
    elif corruption == "role": f.loc[0, "role"] = "holdout"
    elif corruption == "group": f.loc[6, "group_id"] = f.loc[0, "group_id"]
    elif corruption == "duplicate": f.loc[1, "sample_id"] = f.loc[0, "sample_id"]
    elif corruption == "unknown_site": f.loc[0, "source"] = "another_site"
    else: f = f.loc[f.source == "fkg_ub"]
    with pytest.raises(ValueError): partitions(f, "fkg_to_iium")


def test_source_statistics_and_dummy_are_source_training_only():
    frame = synthetic()
    train, val, target = partitions(frame, "fkg_to_iium")
    median = float(train.age_years.median())
    metrics, subgroups, _ = evaluation_report(train, val, target,
        np.full(len(val), median), np.full(len(target), median))
    assert metrics["target"]["model"] == metrics["target"]["source_median"]
    audit = split_audit(frame)["fkg_to_iium"]
    assert audit["source_training_median"] == median
    assert audit["source_training_standardization"] == {"mean": float(train.age_years.mean()), "std": float(train.age_years.std(ddof=1))}
    assert sum(r["n"] for r in subgroups if r["role"] == "target") == len(target)


def test_source_mae_only_stopping_ignores_target_and_retains_min_delta_ties():
    best, epoch, bad = float("inf"), None, 0
    for i, value in enumerate([3., 2., 2.-5e-5, 2., 2.1, 2.2, 2.3], 1):
        best, epoch, bad, _ = advance_selection(best, epoch, bad, i, value)
    assert epoch == 2 and best == 2. and bad == 5
    with pytest.raises(ValueError): advance_selection(best, epoch, bad, 8, np.nan)
    assert "target" not in str(inspect.signature(advance_selection))


def test_training_api_cannot_receive_target_and_target_loader_follows_selection():
    import dental_age.cross_site_training as module
    assert "target" not in str(inspect.signature(module.train_source))
    tree = ast.parse(inspect.getsource(module.train_direction))
    calls = [n for n in ast.walk(tree) if isinstance(n, ast.Call)]
    train_call = next(n for n in calls if isinstance(n.func, ast.Name) and n.func.id == "train_source")
    target_loader = next(n for n in calls if isinstance(n.func, ast.Name) and n.func.id == "loader" and
        any(isinstance(a, ast.Name) and a.id == "target" for a in n.args))
    assert train_call.lineno < target_loader.lineno
    assert not any(isinstance(a, ast.Name) and a.id == "target" for a in train_call.args)
    source = inspect.getsource(module.train_source)
    assert '"source_validation_mae"' in source and '"target_scored_during_selection": False' in source


def test_target_macro_bootstrap_matches_independent_row_replication(monkeypatch):
    monkeypatch.syspath_prepend(str(Path("scripts").resolve()))
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "")
    spec = importlib.util.spec_from_file_location("cross_site_independent_test", "scripts/verify_cross_site.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    f = synthetic().copy()
    # Some groups contain multiple rows, with unequal cluster sizes.
    f.loc[1::4, "group_id"] = f.loc[::4, "group_id"].to_numpy()
    values = f.age_years.to_numpy()+np.random.default_rng(20260903).normal(0, 2, len(f))
    actual = target_comparison(f, values, 28.)
    expected = module.independent_intervals(f, values, 28.)
    for a, b in zip(actual, expected):
        for k, v in a.items():
            if isinstance(v, float): assert v == pytest.approx(b[k], abs=1e-12)
            else: assert v == b[k]


def test_identical_model_and_source_prior_have_exact_zero_paired_difference():
    f = synthetic()
    rows = target_comparison(f, np.full(len(f), 28.), 28.)
    assert all(r["difference_vs_source_median"] == r["conditional_ci95_low"] == r["conditional_ci95_high"] == 0 for r in rows)


@pytest.mark.parametrize("key,value", [("seed", 20260904), ("validation_fold", 1), ("epochs", 30), ("patience", 10),
    ("automatic_full_cv", True), ("target_inference_after_selection_only", False), ("new_training_jobs", 6),
    ("initialization", "mixed_site_checkpoint"), ("batch_size", 4), ("selection", "target_mae")])
def test_reject_unregistered_cross_site_recipe(tmp_path, key, value):
    import yaml
    config = yaml.safe_load(Path("configs/cross-site-screen.yaml").read_text())
    config[key] = value
    p = tmp_path/"invalid.yaml"
    p.write_text(yaml.safe_dump(config))
    with pytest.raises(ValueError, match="frozen two-direction"): verify_spec(p, False)


def test_resolved_direction_recipe_uses_same_architecture_and_fresh_pretraining():
    a = resolved_config("configs/cross-site-screen.yaml", "fkg_to_iium", False)
    b = resolved_config("configs/cross-site-screen.yaml", "iium_to_fkg", False)
    for key in ["seed", "training", "model", "image", "representation", "data", "research"]: assert a[key] == b[key]
    assert a["cross_site"]["initialization"] == b["cross_site"]["initialization"] == "original_external_pretrained_weights"


def test_source_training_loop_selects_best_source_epoch_and_stops_without_target(tmp_path, monkeypatch):
    import dental_age.cross_site_training as module
    from dental_age.cross_validation import named_metrics
    from dental_age.provenance import write_json
    f = synthetic()
    train, val, _ = partitions(f, "fkg_to_iium")
    train, val = train.iloc[:6].copy(), val.iloc[:6].copy()
    class ToyModel(nn.Module):
        def __init__(self):
            super().__init__()
            self.backbone = nn.Linear(1, 2)
            self.head = nn.Linear(2, 1)
        def forward(self, x): return self.head(self.backbone(x)).reshape(-1)
    stats = source_standardization(train)
    model = ToyModel()
    monkeypatch.setattr(module, "initialize", lambda c, t, d: (model, stats, "toy-source-only"))
    monkeypatch.setattr(module, "loader", lambda c, f, r, **kw: [{"image": torch.ones(len(f), 1), "age": torch.tensor(f.age_years.to_numpy(), dtype=torch.float32)}])
    monkeypatch.setattr(torch, "autocast", lambda **kw: contextlib.nullcontext())
    original_scaler = torch.cuda.amp.GradScaler
    monkeypatch.setattr(torch.cuda.amp, "GradScaler", lambda **kw: original_scaler(enabled=False))
    monkeypatch.setattr(torch.cuda, "get_rng_state_all", lambda: [])
    checks = []
    monkeypatch.setattr(module, "log_files", lambda *a, **kw: checks.append(kw["metadata"]))
    errors = iter([3., 2., 1., 1.1, 1.2, 1.3, 1.4, 1.5, 1.])
    def fake_evaluation(model, frame, batches, device):
        assert frame.source.eq("fkg_ub").all()
        out = frame[METADATA].copy()
        out["prediction"] = out.age_years+next(errors)
        return out, named_metrics(out.age_years, out.prediction)
    monkeypatch.setattr(module, "evaluate", fake_evaluation)
    class Run:
        id = "toy"
        def log(self, row, step): assert all(k.startswith("source_validation/") for k in row)
    config = {"cross_site": {"source": "fkg_ub"}, "training": {"backbone_learning_rate": 3e-5, "learning_rate": 2e-4, "weight_decay": 1e-4}}
    _, predictions, selection = module.train_source(config, train, val, tmp_path, tmp_path, Run(), torch.device("cpu"), {})
    assert selection["best_epoch"] == 3 and selection["completed_epochs"] == 8 and selection["bad_epochs"] == 5
    assert not selection["target_scored_during_selection"] and all(not c["target_scored"] for c in checks)
    assert not (tmp_path/"target-predictions.csv").exists()
    assert np.allclose(predictions.prediction-predictions.age_years, 1.)
