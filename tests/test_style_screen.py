import ast
import copy
import inspect
import random
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image
import pytest
import torch
import yaml

from dental_age.representation import RepresentationDataset
from dental_age.style_augmentation import StyleDataset, STYLE, style_parameters
from dental_age.style_screen import require_style_change, paired_comparison, verify_spec


@pytest.fixture
def images(tmp_path):
    values = np.arange(64*128, dtype=np.uint16).reshape(64,128)%256
    Image.fromarray(values.astype('uint8')).convert('RGB').save(tmp_path/'synthetic.png')
    frame = pd.DataFrame([{"sample_id":"synthetic", "age_years":23., "image_path":"synthetic.png"}])
    return frame, tmp_path


def test_parameters_replay_change_with_epoch_and_leave_all_global_rngs_untouched():
    before = random.getstate(), np.random.get_state(), torch.get_rng_state()
    first = style_parameters("synthetic",1)
    assert first == style_parameters("synthetic",1) and first != style_parameters("synthetic",2)
    for name in ["brightness", "contrast", "gamma"]:
        assert STYLE[name][0] <= first[name] <= STYLE[name][1]
    assert random.getstate() == before[0]
    assert np.array_equal(np.random.get_state()[1], before[1][1])
    assert torch.equal(torch.get_rng_state(), before[2])


def test_identity_style_matches_real_baseline_tensor_and_rng(images):
    frame,root = images
    identity = copy.deepcopy(STYLE)
    identity.update(brightness=[1.,1.], contrast=[1.,1.], gamma=[1.,1.], gamma_probability=0.)
    before = torch.get_rng_state()
    baseline = RepresentationDataset(frame,root,"dualview_320",True)[0]["image"]
    after = torch.get_rng_state()
    torch.set_rng_state(before)
    actual = StyleDataset(frame,root,"dualview_320",True,identity,epoch=1)[0]["image"]
    assert torch.equal(actual,baseline) and torch.equal(after,torch.get_rng_state())


def test_style_changes_pixels_but_preserves_baseline_rng_and_shares_view_parameters(images,monkeypatch):
    import dental_age.style_augmentation as module
    frame,root = images
    calls=[]
    original=module.apply_style
    def spy(image,parameters):
        calls.append(copy.deepcopy(parameters))
        return original(image,parameters)
    monkeypatch.setattr(module,"apply_style",spy)
    before=torch.get_rng_state()
    baseline=RepresentationDataset(frame,root,"dualview_320",True)[0]["image"]
    after=torch.get_rng_state()
    torch.set_rng_state(before)
    actual=StyleDataset(frame,root,"dualview_320",True,epoch=1)[0]["image"]
    assert not torch.equal(actual,baseline) and torch.equal(after,torch.get_rng_state())
    assert len(calls)==2 and calls[0]==calls[1]==style_parameters("synthetic",1)
    assert actual.shape==(2,3,320,640) and torch.isfinite(actual).all()


def test_eval_is_exact_and_labels_cannot_affect_training_style(images):
    frame,root=images
    state=torch.get_rng_state()
    expected=RepresentationDataset(frame,root,"dualview_320",False)[0]["image"]
    actual=StyleDataset(frame,root,"dualview_320",False)[0]["image"]
    assert torch.equal(actual,expected) and torch.equal(state,torch.get_rng_state())
    original=StyleDataset(frame,root,"dualview_320",True,epoch=1)[0]
    torch.set_rng_state(state)
    changed=StyleDataset(frame.assign(age_years=76.),root,"dualview_320",True,epoch=1)[0]
    assert torch.equal(original["image"],changed["image"]) and original["age"]!=changed["age"]
    with pytest.raises(ValueError): StyleDataset(frame,root,"dualview_320",True)


def test_frozen_training_and_export_functions_are_copied_without_scientific_changes():
    from dental_age import cross_site_training as old,style_training as new
    for name in ["initialize","evaluate","train_source","train_direction","state_digest"]:
        assert ast.dump(ast.parse(inspect.getsource(getattr(old,name)))) == ast.dump(ast.parse(inspect.getsource(getattr(new,name))))


def test_factor_guard_rejects_hidden_geometry_optimizer_and_sampling_changes():
    control={"seed":20260903,"data":{},"validation_fold":0,"model":{},"image":{"augmentation":"baseline","height":320,"width":640},
        "training":{"backbone_learning_rate":3e-6,"learning_rate":2e-4,"lds_sampling":False},"representation":{},"cross_site":{}}
    candidate=copy.deepcopy(control)
    candidate["image"].update(augmentation="photometric_style_v1",style=copy.deepcopy(STYLE))
    require_style_change(control,candidate)
    for group,key,value in [("training","backbone_learning_rate",3e-5),("training","lds_sampling",True),("image","height",256)]:
        invalid=copy.deepcopy(candidate);invalid[group][key]=value
        with pytest.raises(ValueError):require_style_change(control,invalid)
    invalid=copy.deepcopy(candidate);invalid["image"]["style"]["gamma_probability"]=1.
    with pytest.raises(ValueError):require_style_change(control,invalid)


@pytest.mark.parametrize("key,value",[("seed",20260904),("backbone_lr",1e-5),("new_training_jobs",2),
    ("selection","target_mae"),("primary_metric","mae"),("target_used_for_training",True),("automatic_full_cv",True)])
def test_unregistered_style_protocol_fails_before_data_access(tmp_path,key,value):
    spec=yaml.safe_load(Path("configs/style-screen.yaml").read_text());spec[key]=value
    p=tmp_path/'invalid.yaml';p.write_text(yaml.safe_dump(spec))
    with pytest.raises(ValueError,match="Unregistered"):verify_spec(p,False)


def test_only_target_macro_comparison_is_primary():
    frame=pd.DataFrame({"age_years":np.tile([6.,14.,24.,36.,51.,67.],30),
        "age_bin":np.tile(["0–10","10–18","18–30","30–45","45–60","60+"],30),
        "group_id":[f"synthetic{i}" for i in range(180)]})
    same=frame.age_years.to_numpy()+2
    rows=[*paired_comparison(frame,same,same,"source_validation"),*paired_comparison(frame,same,same,"target")]
    assert [(row["population"],row["metric"]) for row in rows if row["role"]=="primary"]==[("target","macro_mae")]
    assert all(row["candidate_minus_control"]==row["conditional_ci95_low"]==row["conditional_ci95_high"]==0 for row in rows)


def test_tensor_audit_is_seeded_reproducible_and_restores_caller_rng(images):
    from dental_age.style_validation import augmentation_audit
    frame,root=images
    rows=pd.concat([frame.assign(sample_id=f"synthetic-{b}-{i}",age_bin=b,source="iium",cv_fold=1)
                    for b in ["0–10","10–18","18–30","30–45","45–60","60+"] for i in range(2)],ignore_index=True)
    before=torch.get_rng_state()
    first=augmentation_audit(rows,root,{"seed":20260903})
    assert torch.equal(before,torch.get_rng_state())
    torch.rand(3)
    altered=torch.get_rng_state()
    assert first==augmentation_audit(rows,root,{"seed":20260903})
    assert torch.equal(altered,torch.get_rng_state()) and first["seed"]==20260903
