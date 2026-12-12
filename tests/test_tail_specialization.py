"""Sampler parity, guarded continuation decisions and genuine two-branch gradients."""
import ast
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch
from torch import nn

from dental_age.dual_gradcam import gradcam, select_cases, spatial_stats
from dental_age.metrics import age_bins
from dental_age.representation import DualViewModel
from dental_age.tail_specialization import ARMS, choose_candidate, guardrails, paired_comparisons, sampler_weights
from dental_age.training import lds_weights


def base():
    return {"mae": 2.5, "rmse": 3.6, "macro_mae": 3.4, "r2": .93, "prediction_std": 13., "tail_45plus_macro_mae": 6.3}


def test_mild_sampler_matches_original_notebook_formula_and_train_only_api():
    n = json.loads(Path("notebooks/archive/08g1-staged-tail-specialization-guardrails-gradcam.ipynb").read_text())
    nodes = ast.parse("".join(n["cells"][20]["source"])).body
    namespace = {"np": np}
    selected = [node for node in nodes if isinstance(node, (ast.FunctionDef, ast.Assign)) and
        (isinstance(node, ast.FunctionDef) or isinstance(node.value, ast.Constant))]
    exec(compile(ast.Module(body=selected, type_ignores=[]), "notebook-sampler", "exec"), namespace)
    ages = np.r_[np.linspace(3, 35, 300), np.linspace(45, 76, 20)]
    expected = namespace["compute_stage_b_weights"](pd.DataFrame({"age_years": ages}))
    np.testing.assert_allclose(sampler_weights(ages, "mild_tail"), expected, rtol=0, atol=1e-12)
    w = lds_weights(ages)
    np.testing.assert_allclose(sampler_weights(ages, "lds_only"), np.clip(w/w.mean(), .2, 5.5), rtol=0, atol=1e-12)
    masses = [sampler_weights(ages, a)[ages >= 45].sum()/sampler_weights(ages, a).sum() for a in ARMS]
    assert masses[1] > masses[0]


@pytest.mark.parametrize("ages", [[], [-1., 5.], [np.nan, 2.], [np.inf]])
def test_sampler_rejects_invalid_training_labels(ages):
    with pytest.raises(ValueError): sampler_weights(ages, "mild_tail")


@pytest.mark.parametrize("key,value", [("mae", 3.), ("rmse", 4.2), ("macro_mae", 4.),
    ("r2", .8), ("prediction_std", .00235), ("mae", np.nan), ("tail_45plus_macro_mae", None)])
def test_guardrails_reject_individual_failures_and_collapsed_predictions(key, value):
    candidate = base()
    candidate[key] = value
    assert not all(guardrails(candidate, base()).values())


def test_safe_but_small_tail_gain_falls_back_and_substantial_gain_accepts():
    safe = {**base(), "epoch": 1, "tail_45plus_macro_mae": 6.25}
    decision = choose_candidate([safe], base())
    assert not decision["accepted"] and decision["final_epoch"] == 0
    improved = {**safe, "tail_45plus_macro_mae": 6.1}
    assert choose_candidate([improved], base())["accepted"]
    unsafe = {**improved, "prediction_std": .002}
    decision = choose_candidate([unsafe], base())
    assert not decision["candidate_available"] and decision["candidate_epoch"] == 0


def test_best_safe_then_gain_policy_retains_every_eligible_epoch_count():
    eligible = {**base(), "epoch": 1, "mae": 2.74, "macro_mae": 3.74, "tail_45plus_macro_mae": 6.1}
    lower_score = {**base(), "epoch": 2, "mae": 2.25, "macro_mae": 3.05, "tail_45plus_macro_mae": 6.25}
    decision = choose_candidate([eligible, lower_score], base())
    assert decision["candidate_epoch"] == 2 and not decision["accepted"]
    assert decision["safe_and_tail_qualified_epochs"] == 1 and decision["safe_epochs"] == 2


def test_min_delta_ties_retain_first_safe_checkpoint():
    a = {**base(), "epoch": 1, "tail_45plus_macro_mae": 6.}
    b = {**a, "epoch": 2}
    assert choose_candidate([a, b], base())["candidate_epoch"] == 1


class ToyBackbone(nn.Module):
    def __init__(self):
        super().__init__()
        self.stages = nn.Sequential(nn.Conv2d(3, 4, 1), nn.ReLU())
    def forward(self, images): return self.stages(images).mean(dim=(-2, -1))


def test_gradcam_uses_both_actual_forward_branches_and_removes_its_hook():
    torch.manual_seed(20260903)
    model = DualViewModel(ToyBackbone(), 4, 30., 10.)
    with torch.no_grad(): model.head[-1].weight.copy_(torch.linspace(-.3, .4, model.head[-1].in_features).reshape(1, -1))
    images = torch.rand(1, 2, 3, 8, 10)
    model.eval()
    expected = float(model(images)[0])
    prediction, maps = gradcam(model, images)
    assert prediction == expected and len(maps) == 2
    assert all(m.shape == (8, 10) and np.isfinite(m).all() and (m >= 0).all() and (m <= 1).all() for m in maps)
    assert any(m.max() > 0 for m in maps)
    assert not model.backbone.stages[-1]._forward_hooks
    with pytest.raises(ValueError): gradcam(model, images.repeat(2, 1, 1, 1, 1))


def test_degenerate_cam_is_explicit_and_spatial_fractions_are_bounded():
    assert spatial_stats(np.zeros((20, 40)))["degenerate"]
    row = spatial_stats(np.ones((20, 40)))
    assert not row["degenerate"] and row["border_fraction"] == pytest.approx(.36)
    assert row["central_fraction"] == pytest.approx(.36)


def test_case_selection_does_not_use_errors_or_row_order():
    f = pd.DataFrame({"sample_id": [f"s{i}" for i in range(20)], "age_bin": ["0–10"]*10+["60+"]*10, "error": np.arange(20)})
    first = set(select_cases(f).sample_id)
    f.error = -1000
    assert first == set(select_cases(f.sample(frac=1, random_state=20260903)).sample_id) and len(first) == 4


def test_group_bootstrap_preserves_paired_identity_and_tail_metric():
    y = np.tile([8., 14., 24., 36., 50., 67.], 20)
    f = pd.DataFrame({"age_years": y, "group_id": [f"g{i//2}" for i in range(len(y))]})
    predictions = {"base": y+1., "lds_only": y+1., "mild_tail": y+.5}
    rows = paired_comparisons(f, predictions)
    assert len(rows) == 6 and sum(r["role"] == "primary" for r in rows) == 1
    primary = rows[0]
    assert primary["metric"] == "tail_45plus_macro_mae"
    assert primary["difference"] == pytest.approx(-.5)
    assert primary["conditional_ci95_low"] == pytest.approx(-.5) and primary["conditional_ci95_high"] == pytest.approx(-.5)
    assert rows[2]["difference"] == 0 and rows[2]["conditional_ci95_low"] == 0


def test_independent_epoch_decision_and_bootstrap_match_on_nontrivial_errors(monkeypatch):
    import importlib.util
    monkeypatch.syspath_prepend(str(Path("scripts").resolve()))
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "")
    spec = importlib.util.spec_from_file_location("tail_screen_verifier_test", "scripts/verify_tail_screen.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    from dental_age.tail_specialization import GUARDS
    rows = [{**base(), "epoch": 1, "tail_45plus_macro_mae": 6.1},
        {**base(), "epoch": 2, "prediction_std": .00235},
        {**base(), "epoch": 3, "tail_45plus_macro_mae": 6.2}]
    decision, checks = module.independent_decision(rows, base(), GUARDS)
    assert decision == choose_candidate(rows, base()) and not checks[1]["safe"]
    rng = np.random.default_rng(20260903)
    y = np.tile([6., 13., 25., 34., 52., 67.], 20)
    frame = pd.DataFrame({"age_years": y, "group_id": [f"group{i//3}" for i in range(len(y))]})
    predictions = {name: y+rng.normal(0, 2, len(y)) for name in ["base", *ARMS]}
    a, b = paired_comparisons(frame, predictions), module.independent_intervals(frame, predictions)
    for actual, expected in zip(a, b):
        for key, value in actual.items():
            if isinstance(value, float): assert value == pytest.approx(expected[key], abs=1e-12)
            else: assert value == expected[key]
    ages = np.r_[np.linspace(3, 35, 200), np.linspace(46, 72, 30)]
    for arm in ARMS:
        np.testing.assert_allclose(sampler_weights(ages, arm), module.independent_weights(ages, arm), rtol=0, atol=1e-12)


@pytest.mark.parametrize("key,value", [("seed", 20260904), ("validation_fold", 1), ("continuation_epochs", 6),
    ("full_cv_automatic", True), ("batch_size", 4), ("arms", ["mild_tail", "lds_only"])])
def test_spec_rejects_unregistered_seed_fold_budget_or_recipe(tmp_path, key, value):
    import yaml
    from dental_age.tail_specialization import verify_spec
    config = yaml.safe_load(Path("configs/tail-screen.yaml").read_text())
    config[key] = value
    path = tmp_path/"invalid.yaml"
    path.write_text(yaml.safe_dump(config))
    with pytest.raises(ValueError, match="frozen two-arm"):
        verify_spec(path, require_preflight=False)


def test_resolved_arms_differ_only_in_names_and_extra_sampling_factor():
    from dental_age.tail_specialization import resolved_config
    a = resolved_config("configs/tail-screen.yaml", "lds_only", False)
    b = resolved_config("configs/tail-screen.yaml", "mild_tail", False)
    assert {k for k in a if a[k] != b[k]} == {"name", "tail_specialization"}
    assert {k for k in a["tail_specialization"] if a["tail_specialization"][k] != b["tail_specialization"][k]} == {"arm"}
