import numpy as np
import pandas as pd
import pytest
import torch
from torch import nn

from dental_age.cross_site_audit import dual_trace, feature_stats, optimizer_check, select_rows
from dental_age.cross_site_training import state_digest
from dental_age.representation import DualViewModel


def test_training_selection_ignores_order_validation_and_other_site():
    frame = pd.DataFrame([{"sample_id": f"bin{b}-{i}", "source": "iium", "age_bin": str(b), "cv_fold": 1}
                          for b in range(6) for i in range(5)])
    expected = select_rows(frame).sample_id.tolist()
    extra = frame.assign(sample_id=lambda df: "val-"+df.sample_id, cv_fold=0)
    other = frame.assign(sample_id=lambda df: "fkg-"+df.sample_id, source="fkg_ub")
    assert select_rows(pd.concat([other, extra, frame]).sample(frac=1, random_state=42)).sample_id.tolist() == expected
    assert len(expected) == 12
    with pytest.raises(ValueError):
        select_rows(frame.loc[frame.age_bin.ne("0")])


class TinyBackbone(nn.Module):
    def __init__(self):
        super().__init__()
        self.stem = nn.Identity()

    def forward(self, images):
        return self.stem(images).mean(dim=(2, 3))


def test_trace_keeps_views_separate_and_preserves_forward_and_state():
    model = DualViewModel(TinyBackbone(), 3, 20., 10.)
    images = torch.zeros(5, 2, 3, 2, 2)
    images[:, 1] = torch.arange(5)[:, None, None, None]
    before = state_digest(model.state_dict())
    arrays = dual_trace(model, images, batch_size=2, layers=["backbone.stem", "backbone", "head.0", "head.2"])
    assert arrays["backbone/global"].shape == (5, 3)
    assert feature_stats(arrays["backbone/global"])["max_coordinate_std"] == 0
    assert feature_stats(arrays["backbone/local"])["mean_coordinate_std"] > 1
    assert np.array_equal(arrays["prediction/fused"].ravel(), model(images).detach().numpy())
    assert np.all(arrays["prediction/fused"] == 20.)  # Expected zero-initialized head.
    assert state_digest(model.state_dict()) == before
    assert all(not module._forward_hooks and not module._forward_pre_hooks for module in model.modules())
    with torch.no_grad():
        model.head[-1].weight[0, 0] = .3
    arrays = dual_trace(model, images, batch_size=2, layers=["backbone", "head.0", "head.2"])
    assert arrays["prediction/fused"].std() > 0
    assert np.array_equal(arrays["prediction/fused"].ravel(), model(images).detach().numpy())


def test_hooks_removed_when_forward_fails():
    model = DualViewModel(TinyBackbone(), 3, 20., 10.)
    with pytest.raises(ValueError):
        dual_trace(model, torch.zeros(2, 3, 2, 2), layers=["backbone"])
    assert all(not module._forward_hooks and not module._forward_pre_hooks for module in model.modules())


def test_nonfinite_activations_rejected():
    model = DualViewModel(TinyBackbone(), 3, 20., 10.)
    with pytest.raises(ValueError, match="Nonfinite"):
        dual_trace(model, torch.full((2, 2, 3, 2, 2), float("nan")), layers=["backbone"])
    assert all(not module._forward_hooks and not module._forward_pre_hooks for module in model.modules())


def test_adamw_counter_and_source_buffer_tamper_rejected():
    groups = [{"name": name, "params": [i], "lr": .01, "initial_lr": .01, "weight_decay": .001,
               "betas": (.9, .999), "eps": 1e-8} for i, name in enumerate(["backbone", "head"])]
    specs = [{**group, "parameters": ["p"]} for group in groups]
    state = {"epoch": 1, "optimizer": {"param_groups": groups, "state": {0: {"step": 3}, 1: {"step": 3}}},
             "model": {"age_mean": torch.tensor(20.), "age_std": torch.tensor(10.)},
             "scaler": {}, "scheduler": {"last_epoch": 1}}
    history = pd.DataFrame([{"epoch": 1, "optimizer_updates": 3, "amp_skips": 2, "backbone_lr": .01, "head_lr": .01}])
    stats = {"mean": 20., "std": 10.}
    assert optimizer_check(state, history, specs, stats)["optimizer_updates"] == 3
    state["optimizer"]["state"][0]["step"] = 4
    with pytest.raises(ValueError, match="steps"):
        optimizer_check(state, history, specs, stats)
    state["optimizer"]["state"][0]["step"] = 3
    with pytest.raises(ValueError, match="source-training"):
        optimizer_check(state, history, specs, {"mean": 30., "std": 10.})
