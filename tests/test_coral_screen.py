import ast
import copy
import inspect
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image
import pytest
import torch
import yaml

from dental_age.coral import (UDA,COLUMNS,SCOPE,TargetStream,UnlabeledStyleDataset,
    adaptation_partition,adaptation_audit,coral_objective,covariance_loss,require_stateless_backbone)
from dental_age.coral_screen import require_coral_change,paired_comparison,verify_spec
from dental_age.coral_validation import numerical_audit,recursive_digest
from dental_age.representation import DualViewModel
from dental_age.style_augmentation import STYLE,StyleDataset


@pytest.fixture
def images(tmp_path):
    Image.fromarray((np.arange(64*128).reshape(64,128)%256).astype('uint8')).save(tmp_path/'image.png')
    frame=pd.DataFrame([{"sample_id":f"synthetic{i}","image_path":"image.png","group_id":f"synthetic{i}"} for i in range(10)])
    return frame,tmp_path,{"seed":20260903,"image":{"style":STYLE}}


def test_independent_covariance_and_both_gradients():
    assert all(numerical_audit()[key] for key in ['independent_numpy_covariance_parity','both_feature_branches_receive_nonzero_finite_gradients'])
    x=torch.randn(3,5,dtype=torch.float16,requires_grad=True)
    y=torch.randn(4,5,dtype=torch.float16,requires_grad=True)
    with torch.autocast('cpu',dtype=torch.bfloat16): value=covariance_loss(x,y)
    assert value.dtype==torch.float32
    value.backward()
    assert x.grad.abs().sum()>0 and y.grad.abs().sum()>0
    assert covariance_loss(x,x).item()==0


@pytest.mark.parametrize('shapes',[((1,4),(2,4)),((3,5),(3,4)),((2,3,4),(3,4))])
def test_invalid_covariance_shapes_fail(shapes):
    with pytest.raises(ValueError): covariance_loss(torch.ones(shapes[0]),torch.ones(shapes[1]))


def test_unlabeled_dataset_matches_style_pixels_and_rng_without_age_access(images):
    frame,root,config=images
    before=torch.get_rng_state()
    expected=StyleDataset(frame.assign(age_years=22),root,'dualview_320',True,STYLE,epoch=1)[0]['image']
    after=torch.get_rng_state()
    torch.set_rng_state(before)
    actual=UnlabeledStyleDataset(frame,root,config,1)[0]
    assert actual.keys()=={'image','sample_id'} and torch.equal(actual['image'],expected)
    assert torch.equal(torch.get_rng_state(),after)
    for key in ['age_years','age_bin','source','cv_fold']:
        with pytest.raises(ValueError): UnlabeledStyleDataset(frame.assign(**{key:1}),root,config,1)
    escaped=frame.copy();escaped.loc[0,'image_path']='../other.png'
    with pytest.raises(ValueError,match='root'): UnlabeledStyleDataset(escaped,root,config,1)[0]


def test_target_stream_cycles_deterministically_and_restores_source_rng(images):
    frame,root,config=images
    before=torch.get_rng_state().clone()
    def consume():
        stream=TargetStream(config,frame,root,1,'cpu')
        batches=[stream.next() for _ in range(3)]
        assert stream.cycles==1 and stream.exposures==18 and len(stream.ids)==10
        assert [len(b['sample_id']) for b in batches]==[8,2,8]
        return recursive_digest(batches),recursive_digest(stream.state_dict())
    first=consume()
    assert torch.equal(before,torch.get_rng_state()) and consume()==first
    assert torch.equal(before,torch.get_rng_state())


def test_zero_weight_is_exact_with_extra_target_stochastic_forward():
    class Stream:
        def forward(self,model,images):
            with torch.random.fork_rng(devices=[]): return [model.backbone(images[:,i]) for i in range(2)]
    def train(weight):
        torch.manual_seed(20260903)
        model=DualViewModel(torch.nn.Sequential(torch.nn.Flatten(),torch.nn.Linear(4,5),torch.nn.Dropout(.4)),5,22.,8.)
        optimizer=torch.optim.AdamW(model.parameters(),lr=.01)
        x=torch.randn(3,2,1,2,2);y=torch.tensor([11.,24.,53.]);target=torch.randn(2,2,1,2,2)
        for _ in range(3):
            optimizer.zero_grad()
            if weight is None: loss=torch.nn.functional.mse_loss(model(x),y)
            else: loss,_=coral_objective(model,x,y,target,Stream(),torch.nn.functional.mse_loss,weight)
            loss.backward();optimizer.step()
        return recursive_digest([model.state_dict(),optimizer.state_dict(),torch.get_rng_state()])
    assert train(None)==train(0)
    assert train(0)!=train(.1)


def test_batchnorm_and_mutable_buffers_forbid_control_reuse():
    for backbone in [torch.nn.Sequential(torch.nn.Linear(4,5),torch.nn.BatchNorm1d(5)),torch.nn.Linear(4,5)]:
        model=DualViewModel(backbone,5,22.,8.)
        if not any(isinstance(m,torch.nn.BatchNorm1d) for m in backbone.modules()): backbone.register_buffer('mutable',torch.zeros(1))
        with pytest.raises(ValueError): require_stateless_backbone(model)


@pytest.mark.skipif(not Path('data/processed/legacy-v2/development.csv').exists(),reason='Private development manifest unavailable')
def test_real_split_whitelist_is_label_independent_and_group_disjoint():
    frame=pd.read_csv('data/processed/legacy-v2/development.csv')
    actual=adaptation_partition(frame)
    assert list(actual.columns)==COLUMNS and len(actual)==308
    altered=frame.copy();mask=altered.source.eq('fkg_ub')
    altered.loc[mask,'age_years']=np.nan;altered.loc[mask,'age_bin']='unavailable'
    pd.testing.assert_frame_equal(actual,adaptation_partition(altered))
    assert adaptation_audit(frame,actual)['groups']==307
    damaged=frame.copy();one=damaged.index[(damaged.source=='fkg_ub')&(damaged.cv_fold!=0)][0]
    damaged.loc[one,'group_id']=damaged.loc[(damaged.source=='fkg_ub')&(damaged.cv_fold==0),'group_id'].iloc[0]
    with pytest.raises(ValueError,match='leakage'):adaptation_partition(damaged)


def test_base_initialization_loader_eval_and_digest_are_unchanged():
    from dental_age import style_training as old,coral_training as new
    for name in ['initialize','loader','evaluate','state_digest']:
        assert ast.dump(ast.parse(inspect.getsource(getattr(old,name))))==ast.dump(ast.parse(inspect.getsource(getattr(new,name))))
    assert len(new.PAYLOADS)==18 and len(set(new.PAYLOADS))==18


def test_base_verifier_is_copied_with_only_uda_scope_change():
    old=ast.parse(Path('scripts/verify_iium_lr_repair.py').read_text())
    new=ast.parse(Path('scripts/verify_coral_screen.py').read_text().replace('restore(directory, UDA_SCOPE)','restore(directory, SCOPE)'))
    def function(tree):return next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=='verify_model')
    assert ast.dump(function(old))==ast.dump(function(new))


def test_factor_guard_rejects_hidden_recipe_changes():
    old={'seed':20260903,'data':{},'validation_fold':0,'model':{},'image':{},'training':{},'representation':{},'cross_site':{}}
    new={**copy.deepcopy(old),'uda':copy.deepcopy(UDA),'scope':SCOPE}
    require_coral_change(old,new)
    for group,key,value in [('training','learning_rate',.01),('image','height',100),('uda','weight',1.)]:
        bad=copy.deepcopy(new);bad[group][key]=value
        with pytest.raises(ValueError): require_coral_change(old,bad)


@pytest.mark.parametrize('key,value',[('seed',20260904),('backbone_lr',1e-5),('new_training_jobs',2),
    ('selection','target_mae'),('target_labels_used_for_training',True),('target_evaluation_used_for_training',True),
    ('automatic_full_cv',True),('primary_reference','raw')])
def test_unregistered_protocol_fails_before_data_access(tmp_path,key,value):
    spec=yaml.safe_load(Path('configs/coral-screen.yaml').read_text());spec[key]=value
    path=tmp_path/'invalid.yaml';path.write_text(yaml.safe_dump(spec))
    with pytest.raises(ValueError,match='Unregistered'):verify_spec(path,False)


def test_only_style_target_macro_is_primary():
    frame=pd.DataFrame({'age_years':np.tile([6.,14.,24.,36.,51.,67.],30),'age_bin':np.tile(list('abcdef'),30),
        'group_id':[f'synthetic{i}' for i in range(180)]})
    values=frame.age_years.to_numpy()+2
    rows=[r for reference in ['style','raw'] for role in ['source_validation','target']
          for r in paired_comparison(frame,values,values,role,reference)]
    assert len(rows)==8 and [(r['reference'],r['population'],r['metric']) for r in rows if r['role']=='primary']==[('style','target','macro_mae')]
    assert all(r['candidate_minus_control']==r['conditional_ci95_low']==r['conditional_ci95_high']==0 for r in rows)


def test_target_forward_bypasses_age_head_and_reaches_backbone():
    class Stream:
        def forward(self,model,images): return [model.backbone(images[:,i]) for i in range(2)]
    model=DualViewModel(torch.nn.Sequential(torch.nn.Flatten(),torch.nn.Linear(4,5)),5,22.,8.)
    calls=[]
    hook=model.head.register_forward_hook(lambda *args:calls.append(1))
    loss,parts=coral_objective(model,torch.randn(3,2,1,2,2),torch.tensor([10.,20.,50.]),
        torch.randn(4,2,1,2,2),Stream(),torch.nn.functional.mse_loss)
    assert len(calls)==1
    gradient=torch.autograd.grad(parts[3],next(model.backbone.parameters()))[0]
    assert torch.isfinite(gradient).all() and gradient.abs().sum()>0
    hook.remove()
