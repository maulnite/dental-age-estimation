import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch
from torch import nn

spec = importlib.util.spec_from_file_location("dinov3_audit", "scripts/audit_dinov3_collapse.py")
audit = importlib.util.module_from_spec(spec)
spec.loader.exec_module(audit)


def test_constant_float32_predictions_do_not_gain_artificial_variation():
    values = np.full(16, np.float32(24.31374), dtype=np.float32)
    summary = audit.vector_summary(values)
    assert summary["std"] == 0
    assert summary["unique"] == 1
    assert summary["finite"]


def test_feature_summary_distinguishes_variable_representation_from_large_constant_bias():
    features = np.array([[100., 2., -1.], [100., 4., 1.], [100., 6., 3.]])
    summary = audit.representation_summary(features)
    assert summary["varying_coordinates_above_1e_minus6"] == 2
    assert summary["mean_coordinate_std"] == pytest.approx(np.std(features, axis=0).mean())
    constant = audit.representation_summary(np.repeat(features[:1], 4, axis=0))
    assert constant["mean_coordinate_std"] == 0


def test_zero_initialized_parameter_has_no_misleading_relative_drift():
    initial = {"bias": torch.zeros(1), "weight": torch.tensor([3., 4.])}
    saved = {"bias": torch.tensor([.1]), "weight": torch.tensor([6., 8.])}
    rows = audit.compare_states(initial, saved, list(initial))
    assert rows[0]["relative_l2_change"] is None
    assert rows[1]["relative_l2_change"] == pytest.approx(1)
    assert all(r["finite"] for r in rows)


def test_audit_input_selection_is_deterministic_and_training_only():
    frame = pd.DataFrame({"cv_fold": [0, 1, 2, 0, 3, 4], "source": ["a", "a", "b", "b", "a", "b"],
                          "age_bin": ["young", "young", "young", "old", "old", "old"]})
    first = audit.select_training_rows(frame, 4)
    second = audit.select_training_rows(frame, 4)
    assert first.index.tolist() == second.index.tolist()
    assert (first.cv_fold != 0).all()
    assert first.index.is_unique
    with pytest.raises(ValueError):
        audit.select_training_rows(frame, 5)


def test_zero_head_expected_first_step_blocks_backbone_gradient_without_disconnection():
    class Model(nn.Module):
        def __init__(self):
            super().__init__()
            self.backbone = nn.Linear(3, 2)
            self.head = nn.Linear(2, 1)
            nn.init.zeros_(self.head.weight)
            nn.init.zeros_(self.head.bias)

        def forward(self, x):
            return self.head(self.backbone(x)).reshape(-1)

    torch.manual_seed(20260903)
    model = Model()
    x, y = torch.randn(4, 3), torch.tensor([2., 4., 6., 8.])
    criterion = nn.HuberLoss(delta=5.)
    before = audit.gradient_audit(model, x, y, criterion)
    assert before["backbone"]["l2_norm"] == 0
    assert before["head"]["l2_norm"] > 0
    optimizer = torch.optim.SGD(model.parameters(), lr=.01)
    criterion(model(x), y).backward()
    optimizer.step()
    after = audit.gradient_audit(model, x, y, criterion)
    assert after["backbone"]["l2_norm"] > 0


def test_canary_successful_update_batches_match_despite_different_amp_skips(monkeypatch):
    def execute(skip_attempts):
        selected, latest = [], []

        class Model(nn.Module):
            def __init__(self):
                super().__init__()
                self.fc = nn.Linear(1, 1)

            def cuda(self):
                return self

            def get_classifier(self):
                return self.fc

            def forward(self, x):
                latest[:] = [int(x[0, 0])]
                return self.fc(x)

        class Scaler:
            def __init__(self, **kwargs):
                self.attempt, self.value = 0, 65536.

            def scale(self, loss):
                return loss

            def unscale_(self, optimizer):
                pass

            def get_scale(self):
                return self.value

            def step(self, optimizer):
                if self.attempt not in skip_attempts:
                    selected.append(latest[0])
                    optimizer.step()

            def update(self):
                if self.attempt in skip_attempts:
                    self.value /= 2
                self.attempt += 1

        monkeypatch.setattr(audit, "build_backbone", lambda *args, **kwargs: Model())
        monkeypatch.setattr(audit, "layer_trace", lambda *args, **kwargs: {"prediction": {"std": 1.}, "layers": {}})
        monkeypatch.setattr(audit.torch.cuda.amp, "GradScaler", Scaler)
        monkeypatch.setattr(audit.torch.cuda, "empty_cache", lambda: None)
        case = {"name":"test", "model_id":"test", "backbone_lr":.0002, "head_lr":.0002, "amp":False}
        config = {"seed":20260903, "weights":"unused", "batch_size":1, "max_updates":4, "max_attempts":12}
        result = audit.run_canary(case, torch.arange(4.).reshape(-1, 1), torch.arange(4.), config)
        assert result["status"] == "complete"
        return selected

    assert execute(set()) == execute({0, 2, 5}) == [0, 1, 2, 3]
