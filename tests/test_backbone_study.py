import ast
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch
from torch import nn
import yaml

from dental_age.backbones import REGISTRY, DIAGNOSTIC_MODELS, StandardizedHead, StandardizedHuber
from dental_age.backbone_study import jobs, verify_study, checked_payload
from dental_age.backbone_probes import fit_probe, persist_probe_predictions
from dental_age.backbone_reporting import paired_group_bootstrap
from dental_age.provenance import environment, file_hash


def test_probe_float32_csv_roundtrip_preserves_original_values_and_small_bias(tmp_path):
    from dental_age.cross_validation import named_metrics, _same_metrics
    prediction = np.array([7.1234567, 16.987655, 27.123455, 38.987656, 57.123455, 68.987656], dtype=np.float32)
    frame = pd.DataFrame({'age_years':prediction.astype(np.float64) + .01})
    path = tmp_path / 'predictions.csv'
    saved, metrics = persist_probe_predictions(frame, prediction, path)
    assert saved.prediction.dtype == np.float64
    assert np.array_equal(saved.prediction, prediction.astype(np.float64))
    assert _same_metrics(metrics, named_metrics(frame.age_years, prediction))
    restored = pd.read_csv(path)
    assert _same_metrics(metrics, named_metrics(restored.age_years, restored.prediction))
    assert abs(metrics['bias'] + .01) < 1e-12


@pytest.mark.parametrize("masked", [False, True])
@pytest.mark.parametrize("fused,separate", [(True, False), (True, True), (False, False)])
def test_stable_rope_attention_preserves_float32_outputs_gradients_state_and_rng(masked, fused, separate):
    from timm.models.eva import EvaAttention
    from dental_age.stable_attention import StableEvaAttention
    settings = dict(dim=16, num_heads=2, num_prefix_tokens=1, norm_layer=nn.LayerNorm, qkv_fused=fused, qkv_bias_separate=separate)
    original = EvaAttention(**settings)
    original.fused_attn = False
    adapted = EvaAttention(**settings)
    adapted.load_state_dict(original.state_dict())
    before_rng = torch.get_rng_state().clone()
    adapted.__class__ = StableEvaAttention
    assert torch.equal(before_rng, torch.get_rng_state())
    assert original.state_dict().keys() == adapted.state_dict().keys()
    for key in original.state_dict():
        assert torch.equal(original.state_dict()[key], adapted.state_dict()[key])
    x = torch.randn(2, 9, 16, requires_grad=True)
    y = x.detach().clone().requires_grad_(True)
    mask = torch.ones(9, 9, dtype=torch.bool) if masked else None
    if mask is not None:
        mask[:, -1] = False
    expected = original(x, attn_mask=mask)
    actual = adapted(y, attn_mask=mask)
    assert torch.equal(expected, actual)
    expected.sum().backward()
    actual.sum().backward()
    assert torch.equal(x.grad, y.grad)
    for first, second in zip(original.parameters(), adapted.parameters()):
        assert torch.equal(first.grad, second.grad)


def test_pinned_dinov3_factory_uses_eva_attention_and_adapts_all_twelve_blocks():
    import timm
    from dental_age.stable_attention import StableEvaAttention, stabilize_dinov3_attention
    model = timm.create_model(REGISTRY['vit_small_patch16_dinov3']['architecture'], pretrained=False, num_classes=0)
    keys = list(model.state_dict())
    rng = torch.get_rng_state().clone()
    stabilize_dinov3_attention(model)
    assert sum(isinstance(m, StableEvaAttention) for m in model.modules()) == 12
    assert list(model.state_dict()) == keys
    assert torch.equal(rng, torch.get_rng_state())


def test_initial_queue_contains_exactly_required_single_seed_jobs_without_duplicates():
    study = {"models": list(REGISTRY), "folds": list(range(5)), "diagnostics": list(DIAGNOSTIC_MODELS)}
    queue = jobs(study)
    assert len(queue) == len({j[0] for j in queue}) == 40
    assert sum(j[1] == "probe" for j in queue) == 6
    assert sum(j[1] == "native" for j in queue) == 30
    assert sum(j[1] == "diagnostic" for j in queue) == 4
    assert sum(j[1] != "probe" and j[2] != "efficientnet_b0_imagenet" or j[1] == "diagnostic" for j in queue) == 29
    assert all(j[3] == 0 for j in queue if j[1] in {"probe", "diagnostic"})
    assert all(j[2] == "efficientnet_b0_imagenet" for j in queue[:5])


def test_study_epoch_loop_is_ast_identical_to_the_completed_baseline():
    def loop(name):
        tree = ast.parse(Path(name).read_text())
        return ast.dump(next(n for n in ast.walk(tree) if isinstance(n, ast.For) and isinstance(n.target, ast.Name) and n.target.id == "epoch"), include_attributes=False)
    assert loop("src/dental_age/training.py") == loop("src/dental_age/backbone_training.py")


def test_standardized_huber_matches_z_space_loss_and_gradients():
    prediction = torch.tensor([3., 13., 80., 27.], requires_grad=True)
    target = torch.tensor([8., 14., 64., 22.])
    std = 13.75
    actual = StandardizedHuber(std)(prediction, target)
    expected = nn.HuberLoss(delta=5/std)(prediction/std, target/std)
    assert torch.allclose(actual, expected, atol=1e-7)
    actual_gradient = torch.autograd.grad(actual, prediction, retain_graph=True)[0]
    expected_gradient = torch.autograd.grad(expected, prediction)[0]
    assert torch.allclose(actual_gradient, expected_gradient, atol=1e-7)


def test_standardized_head_initial_prediction_is_training_mean_and_returns_age_units():
    head = StandardizedHead(nn.Identity(), 3, mean=28., std=12.)
    assert torch.equal(head(torch.randn(5, 3)), torch.full((5,), 28.))
    assert sum(p.numel() for p in head.head.parameters()) > 0
    with pytest.raises(ValueError):
        StandardizedHead(nn.Identity(), 3, mean=28., std=0.)


def test_probe_grouped_inner_cv_and_scaler_never_see_outer_validation():
    generator = np.random.default_rng(20260903)
    features = generator.normal(size=(40, 4))
    labels = features[:, 0] * 3 + 25
    groups = np.repeat(np.arange(20), 2)
    strata = np.tile(["a", "b"], 20)
    search, splits = fit_probe(features, labels, groups, strata, 20260903)
    for train, validation in splits:
        assert not set(groups[train]) & set(groups[validation])
    assert np.allclose(search.best_estimator_.named_steps["standardscaler"].mean_, features.mean(axis=0))
    assert search.estimator.steps[0][0] == "standardscaler"
    assert len(search.cv_results_["params"]) == 6
    assert np.isfinite(search.predict(np.ones((2, 4))*1000)).all()


def test_paired_error_bootstrap_keeps_group_units_and_correct_difference():
    frame = pd.DataFrame({"age_years": [10., 20., 30., 40.], "group_id": ["g1", "g1", "g2", "g3"]})
    predictions = {"first": frame.age_years + [1., 2., 3., 4.], "second": frame.age_years + [3., 4., 5., 6.]}
    rows, correlation, _ = paired_group_bootstrap(frame, predictions, 20260903, draws=100)
    assert rows[0]["resampled_groups"] == 3
    assert rows[0]["mae_difference"] == 2
    assert rows[0]["conditional_ci95_low"] == pytest.approx(2)
    assert rows[0]["conditional_ci95_high"] == pytest.approx(2)
    assert correlation.loc["first", "second"] == pytest.approx(1)


def test_payload_validation_rejects_incomplete_jobs_and_tampered_files(tmp_path):
    (tmp_path/"result.json").write_text(json.dumps({"status":"complete","scope":"test","holdout_evaluated":False,"artifact":"test:v0"}))
    (tmp_path/"data.json").write_text("{}")
    (tmp_path/"checksums.json").write_text(json.dumps({"data.json":file_hash(tmp_path/"data.json")}))
    checked_payload(tmp_path, "test")
    (tmp_path/"data.json").write_text('{"tampered":true}')
    with pytest.raises(ValueError,match="checksum"):
        checked_payload(tmp_path, "test")


def test_policy_permits_one_initial_seed_and_all_six_candidates():
    policy = yaml.safe_load(Path("configs/comparison-policy.yaml").read_text())
    assert policy["randomness"]["initial_training_seeds"] == [20260903]
    assert policy["randomness"]["maximum_initial_training_seeds"] == 1
    assert set(policy["backbone_comparison"]["planned_members"]) == set(REGISTRY)


@pytest.mark.parametrize("change", ["study-seed", "second-seed", "source-drift", "failed-preflight"])
def test_runtime_guard_rejects_seed_expansion_drift_and_unverified_preflight(tmp_path, change):
    policy = yaml.safe_load(Path("configs/comparison-policy.yaml").read_text())
    manifest, weights, cache, code = [tmp_path / name for name in ("development.csv", "weights.json", "cache.json", "code.py")]
    for path in (manifest, weights, cache, code):
        path.write_text("{}")
    policy["data"]["manifest"] = str(manifest)
    policy["data"]["manifest_sha256"] = file_hash(manifest)
    if change == "second-seed":
        policy["randomness"]["initial_training_seeds"].append(20260904)
    policy_path = tmp_path / "policy.yaml"
    policy_path.write_text(yaml.safe_dump(policy))
    preflight = {key: True for key in ("all_passed", "remote_restore_sha256_match", "baseline_initial_state_bitwise_equal", "baseline_cpu_rng_equal", "baseline_epoch_loop_ast_equal")}
    preflight.update(weights_sha256=file_hash(weights), policy_sha256=file_hash(policy_path), training_seed=20260903, environment=environment())
    if change == "failed-preflight":
        preflight["baseline_epoch_loop_ast_equal"] = False
    preflight_path = tmp_path / "preflight.json"
    preflight_path.write_text(json.dumps(preflight))
    study = {"policy":str(policy_path),"policy_sha256":file_hash(policy_path),"weights":str(weights),"weights_sha256":file_hash(weights),
             "preflight":str(preflight_path),"preflight_sha256":file_hash(preflight_path),"seed":20260903,
             "models":list(REGISTRY),"diagnostics":list(DIAGNOSTIC_MODELS),"folds":list(range(5)),
             "holdout_evaluated":False,"concurrent_training_processes":1,
             "source_sha256":{str(code):file_hash(code)},"pixel_cache":{"audit":str(cache),"audit_sha256":file_hash(cache)},
             "output":"runs/test-only"}
    if change == "study-seed":
        study["seed"] = 20260904
    elif change == "source-drift":
        code.write_text("changed")
    study_path = tmp_path / "study.yaml"
    study_path.write_text(yaml.safe_dump(study))
    with pytest.raises(ValueError, match="single initial training seed|source changed|preflight has not passed"):
        verify_study(study_path)
