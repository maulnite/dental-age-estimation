import ast
import importlib.util
from pathlib import Path

import pytest
import torch
from torch import nn
import yaml

from dental_age.backbones import StandardizedHead, StandardizedHuber
from dental_age.convnext_lr import grouped_optimizer, optimizer_specification
from dental_age.provenance import file_hash

spec = importlib.util.spec_from_file_location("lr_preflight", "scripts/preflight_convnext_lr.py")
preflight = importlib.util.module_from_spec(spec)
spec.loader.exec_module(preflight)


def settings():
    return {"learning_rate": 2e-4, "backbone_learning_rate": 3e-5,
            "weight_decay": 1e-4, "clip_grad_norm": 5.}


def test_two_group_optimizer_keeps_all_parameters_in_original_order_with_explicit_decay():
    model = StandardizedHead(nn.Linear(3, 5), 5, 28., 12.)
    before = torch.get_rng_state().clone()
    optimizer = grouped_optimizer(model, settings())
    assert torch.equal(before, torch.get_rng_state())
    assert [id(p) for group in optimizer.param_groups for p in group["params"]] == [id(p) for p in model.parameters()]
    groups = optimizer_specification(model, optimizer)
    assert [g["initial_lr"] for g in groups] == [3e-5, 2e-4]
    assert all(g["weight_decay"] == 1e-4 for g in groups)
    assert all(name.startswith("backbone.") for name in groups[0]["parameters"])
    assert all(name.startswith("head.") for name in groups[1]["parameters"])
    assert sum(g["elements"] for g in groups) == sum(p.numel() for p in model.parameters())


def test_equal_lr_one_and_two_groups_preserve_dropout_rng_adamw_moments_and_full_cosine():
    torch.manual_seed(20260903)
    model = StandardizedHead(nn.Sequential(nn.Linear(3, 5), nn.Dropout(.3)), 5, 28., 12.)
    proof = preflight.equal_group_parity(model, torch.randn(8, 3), torch.arange(8.) + 20,
                                       settings(), StandardizedHuber(12.), 20)
    assert proof["bitwise_states_and_moments_equal"]
    assert proof["updates_per_arm"] == 20


def test_lower_lr_matches_scaled_backbone_updates_while_head_schedule_keeps_absolute_floor():
    model = StandardizedHead(nn.Linear(3, 5), 5, 28., 12.)
    optimizer = grouped_optimizer(model, settings())
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=20, eta_min=1e-6)
    for _ in range(20):
        optimizer.step()
        scheduler.step()
    assert scheduler.get_last_lr() == [1e-6, 1e-6]


def test_optimizer_partition_rejects_missing_parameters_and_frozen_backbones():
    model = StandardizedHead(nn.Linear(3, 5), 5, 28., 12.)
    model.extra = nn.Parameter(torch.ones(1))
    with pytest.raises(ValueError, match="coverage"):
        grouped_optimizer(model, settings())
    del model.extra
    model.backbone.weight.requires_grad_(False)
    with pytest.raises(ValueError, match="frozen"):
        grouped_optimizer(model, settings())


def test_lr_training_epoch_loop_only_adds_observation_fields():
    def loop(path):
        tree = ast.parse(Path(path).read_text())
        node = next(n for n in ast.walk(tree) if isinstance(n, ast.For) and isinstance(n.target, ast.Name) and n.target.id == "epoch")
        for value in ast.walk(node):
            if isinstance(value, ast.Dict):
                keep = [i for i, key in enumerate(value.keys) if not isinstance(key, ast.Constant)
                        or key.value not in {"head_learning_rate", "val_prediction_std", "val_prediction_unique"}]
                value.keys = [value.keys[i] for i in keep]
                value.values = [value.values[i] for i in keep]
        return ast.dump(node, include_attributes=False)
    assert loop("src/dental_age/convnext_lr_training.py") == loop("src/dental_age/backbone_training.py")


@pytest.mark.parametrize("change", ["seed", "fold", "extra-model", "head-lr", "source"])
def test_followup_guard_rejects_expanded_scope_and_source_drift(tmp_path, monkeypatch, change):
    import dental_age.convnext_lr as family
    config = yaml.safe_load(Path("configs/convnext-lr-followup.yaml").read_text())
    study = tmp_path / "study.yaml"
    study.write_text("{}")
    source = tmp_path / "source.py"
    source.write_text("original")
    config.update(study=str(study), study_sha256=file_hash(study), source_sha256={str(source): file_hash(source)})
    monkeypatch.setattr(family, "verify_study", lambda _: ({}, {}))
    if change == "seed":
        config["seed"] += 1
    elif change == "fold":
        config["folds"] = [0, 1]
    elif change == "extra-model":
        config["models"].append("extra")
    elif change == "head-lr":
        config["head_lr"] = 3e-4
    else:
        source.write_text("changed")
    path = tmp_path / "spec.yaml"
    path.write_text(yaml.safe_dump(config))
    with pytest.raises(ValueError, match="restricted|source changed"):
        family.verify_followup(path, require_preflight=False)
