import copy
import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import yaml

from dental_age.iium_lr_repair import require_single_change, paired_comparison, recovery, scientific_changes, verify_spec


def configs():
    control = {"seed":20260903,"data":{"manifest":"development.csv"},"validation_fold":0,
        "model":{"id":"convnext_tiny_dinov3"},"image":{"height":320,"width":640},
        "training":{"backbone_learning_rate":3e-5,"learning_rate":2e-4,"amp":True},
        "representation":{"variant":"dualview_320"},"cross_site":{"direction":"iium_to_fkg"}}
    candidate = copy.deepcopy(control)
    candidate["training"]["backbone_learning_rate"] = 3e-6
    return control,candidate


def test_single_factor_accepts_identity_metadata_but_rejects_hidden_scientific_changes():
    control,candidate = configs()
    candidate["name"] = "separate-study"
    candidate["research"] = {"control":"prior-run"}
    require_single_change(control,candidate)
    assert set(scientific_changes(control,candidate)) == {"training.backbone_learning_rate"}
    for field,key,value in [("training","amp",False),("training","learning_rate",1e-4),
                            ("image","height",256),("cross_site","direction","fkg_to_iium")]:
        changed = copy.deepcopy(candidate)
        changed[field][key] = value
        with pytest.raises(ValueError): require_single_change(control,changed)
    with pytest.raises(ValueError): require_single_change(control,control)


@pytest.mark.parametrize("key,value",[("seed",20260904),("backbone_lr",1e-5),("head_lr",3e-4),
    ("new_training_jobs",2),("selection","target_mae"),("epochs",30),
    ("additional_training_seeds",True),("automatic_full_cv",True),("target_used_for_selection",True)])
def test_unregistered_protocol_rejected_before_loading_data(tmp_path,key,value):
    spec = yaml.safe_load(Path("configs/iium-lr-repair.yaml").read_text())
    spec[key] = value
    path = tmp_path/"invalid.yaml"
    path.write_text(yaml.safe_dump(spec))
    with pytest.raises(ValueError,match="Unregistered"): verify_spec(path,False)


def test_paired_group_bootstrap_matches_independent_unequal_cluster_row_resampling(monkeypatch):
    monkeypatch.syspath_prepend(str(Path("scripts").resolve()))
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES","")
    spec = importlib.util.spec_from_file_location("independent_repair_test","scripts/verify_iium_lr_repair.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    frame = pd.DataFrame({"group_id":[f"group{i//2 if i%3 else i}" for i in range(180)],
        "age_bin":np.tile(["0–10","10–18","18–30","30–45","45–60","60+"],30),
        "age_years":np.tile([6.,14.,24.,36.,51.,67.],30)})
    prior = frame.age_years.to_numpy()+3
    candidate = frame.age_years.to_numpy()+np.random.default_rng(20260903).normal(0,2,len(frame))
    actual = paired_comparison(frame,candidate,prior,"source_validation")
    expected = module.independent_pairs(frame,candidate,prior,"source_validation")
    for left,right in zip(actual,expected):
        for key,value in right.items():
            if isinstance(value,float): assert left[key] == pytest.approx(value,abs=1e-12)
            else: assert left[key] == value
    equal = paired_comparison(frame,prior,prior,"target")
    assert all(row["candidate_minus_control"] == row["conditional_ci95_low"] == row["conditional_ci95_high"] == 0 for row in equal)
    assert all(row["role"] == "secondary" for row in equal)


@pytest.mark.parametrize("mae,spread,accepted",[(9.8,1.,True),(9.81,1.,False),(8.,.1,False)])
def test_source_recovery_needs_both_accuracy_and_nonconstant_predictions(mae,spread,accepted):
    spec = {"source_recovery_minimum_prediction_std":1.,"source_recovery_minimum_gain_vs_median":.5}
    result = recovery(spec,{"model":{"mae":mae,"prediction_std":spread},"source_median":{"mae":10.3}})
    assert result["recovered_by_registered_source_criteria"] == accepted
    assert result["source_only"] and not result["used_for_checkpoint_selection"] and not result["automatic_promotion"]
