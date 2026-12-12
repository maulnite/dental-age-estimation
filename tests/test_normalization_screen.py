import ast
import copy
import inspect
import json
from pathlib import Path
import random
import textwrap

import numpy as np
import pandas as pd
from PIL import Image
import pytest
import torch
import yaml

from dental_age.intensity_normalization import INTENSITY, NormalizedDataset, normalize_image, normalized_views
from dental_age.normalization_validation import reference_image, preprocessing_audit
from dental_age.normalization_screen import paired_comparison, require_normalization_change, verify_spec
from dental_age.representation import RepresentationDataset, crop_bbox, letterbox


@pytest.fixture
def images(tmp_path):
    array = np.zeros((64,128,3),dtype=np.uint8)
    array[8:57,17:119] = np.random.default_rng(20260903).integers(0,256,(49,102,3),dtype=np.uint8)
    Image.fromarray(array).save(tmp_path/'synthetic.png')
    return pd.DataFrame([{'sample_id':'synthetic','age_years':23.,'image_path':'synthetic.png'}]),tmp_path


def test_independent_reference_body_matches_original_notebook_function():
    notebook=json.loads(Path('notebooks/archive/04-domain-robust-age-regression.ipynb').read_text())
    functions=[node for cell in notebook['cells'] if cell['cell_type']=='code'
        for node in ast.parse(''.join(cell['source'])).body
        if isinstance(node,ast.FunctionDef) and node.name=='normalized_image']
    assert len(functions)==1
    reference=ast.parse(inspect.getsource(reference_image)).body[0]
    functions[0].name=reference.name
    assert ast.dump(functions[0])==ast.dump(reference)


@pytest.mark.parametrize('kind',['black','constant','gradient','color','single_outlier'])
def test_normalization_is_pixel_exact_to_notebook_including_degenerate_percentiles(kind):
    array=np.zeros((32,64,3),dtype=np.uint8)
    if kind=='constant': array[:]=117
    elif kind=='gradient': array[:]=np.arange(64,dtype=np.uint8)[None,:,None]*4
    elif kind=='color': array=np.random.default_rng(20260903).integers(0,256,array.shape,dtype=np.uint8)
    elif kind=='single_outlier': array[0,0]=255
    image=Image.fromarray(array)
    actual=np.asarray(normalize_image(image))
    assert np.array_equal(actual,np.asarray(reference_image(image)))
    assert actual.dtype==np.uint8 and actual.shape==array.shape
    assert np.array_equal(actual[...,0],actual[...,1]) and np.array_equal(actual[...,1],actual[...,2])


def test_normalization_is_deterministic_and_consumes_no_global_rng(images):
    frame,root=images
    with Image.open(root/'synthetic.png') as image:
        py,np_state,torch_state=random.getstate(),np.random.get_state(),torch.get_rng_state()
        first=normalize_image(image)
        assert np.array_equal(np.asarray(first),np.asarray(normalize_image(image)))
        assert random.getstate()==py and np.array_equal(np.random.get_state()[1],np_state[1])
        assert torch.equal(torch_state,torch.get_rng_state())


def test_views_normalize_whole_original_once_and_preserve_raw_crop(images,monkeypatch):
    import dental_age.intensity_normalization as module
    _,root=images
    calls=[]
    original=module.normalize_image
    def spy(image,settings):
        calls.append(image.size)
        return original(image,settings)
    monkeypatch.setattr(module,'normalize_image',spy)
    with Image.open(root/'synthetic.png') as raw:
        result=normalized_views(raw,'dualview_320')
        normalized=original(raw)
        expected=[letterbox(normalized,320,640),letterbox(normalized.crop(crop_bbox(raw)),320,640)]
        assert calls==[raw.size]
        assert all(np.array_equal(np.asarray(a),np.asarray(b)) for a,b in zip(result,expected))


@pytest.mark.parametrize('train',[False,True])
def test_identity_preprocessing_replays_baseline_tensor_and_rng_exactly(images,monkeypatch,train):
    import dental_age.intensity_normalization as module
    frame,root=images
    monkeypatch.setattr(module,'normalize_image',lambda image,settings:image.convert('RGB'))
    state=torch.get_rng_state()
    expected=RepresentationDataset(frame,root,'dualview_320',train)[0]['image']
    after=torch.get_rng_state()
    torch.set_rng_state(state)
    actual=NormalizedDataset(frame,root,'dualview_320',train)[0]['image']
    assert torch.equal(expected,actual) and torch.equal(after,torch.get_rng_state())


def test_labels_do_not_affect_pixels_and_evaluation_replays_without_rng(images):
    frame,root=images
    state=torch.get_rng_state()
    first=NormalizedDataset(frame,root,'dualview_320',False)[0]
    second=NormalizedDataset(frame.assign(age_years=71.),root,'dualview_320',False)[0]
    assert torch.equal(first['image'],second['image']) and first['age']!=second['age']
    assert torch.equal(state,torch.get_rng_state())
    assert first['image'].shape==(2,3,320,640) and torch.isfinite(first['image']).all()


def test_only_dataset_view_call_changes_in_original_getitem():
    original=ast.parse(textwrap.dedent(inspect.getsource(RepresentationDataset.__getitem__)))
    new=ast.parse(textwrap.dedent(inspect.getsource(NormalizedDataset.__getitem__)))
    calls=[node for node in ast.walk(new) if isinstance(node,ast.Call) and isinstance(node.func,ast.Name) and node.func.id=='normalized_views']
    assert len(calls)==1
    calls[0].func.id='views';calls[0].args=calls[0].args[:2]
    assert ast.dump(original)==ast.dump(new)


def test_frozen_initialization_optimization_selection_and_export_functions_are_identical():
    from dental_age import cross_site_training as old,normalization_training as new
    for name in ['initialize','evaluate','train_source','train_direction','state_digest']:
        assert ast.dump(ast.parse(inspect.getsource(getattr(old,name))))==ast.dump(ast.parse(inspect.getsource(getattr(new,name))))


def test_factor_guard_rejects_style_optimizer_geometry_and_sampling_changes():
    control={'seed':20260903,'data':{},'validation_fold':0,'model':{},'image':{'augmentation':'baseline','height':320},
        'training':{'backbone_learning_rate':3e-6,'lds_sampling':False},'representation':{},'cross_site':{}}
    candidate=copy.deepcopy(control)
    candidate['image'].update(preprocessing='percentile_clahe_v1',intensity=copy.deepcopy(INTENSITY))
    require_normalization_change(control,candidate)
    for group,key,value in [('image','augmentation','photometric_style_v1'),('image','height',256),
            ('training','backbone_learning_rate',3e-5),('training','lds_sampling',True)]:
        invalid=copy.deepcopy(candidate);invalid[group][key]=value
        with pytest.raises(ValueError): require_normalization_change(control,invalid)
    invalid=copy.deepcopy(candidate);invalid['image']['intensity']['clahe_clip_limit']=4.
    with pytest.raises(ValueError): require_normalization_change(control,invalid)


@pytest.mark.parametrize('key,value',[('seed',20260904),('backbone_lr',1e-5),('new_training_jobs',2),
    ('selection','target_mae'),('primary_metric','mae'),('target_used_for_training',True),
    ('style_combined',True),('automatic_full_cv',True)])
def test_unregistered_protocol_fails_before_dataset_access(tmp_path,key,value):
    spec=yaml.safe_load(Path('configs/normalization-screen.yaml').read_text());spec[key]=value
    path=tmp_path/'invalid.yaml';path.write_text(yaml.safe_dump(spec))
    with pytest.raises(ValueError,match='Unregistered'):verify_spec(path,False)


def test_only_normalized_minus_raw_target_macro_is_primary():
    frame=pd.DataFrame({'age_years':np.tile([6.,14.,24.,36.,51.,67.],30),
        'age_bin':np.tile(['0–10','10–18','18–30','30–45','45–60','60+'],30),
        'group_id':[f'synthetic{i}' for i in range(180)]})
    values=frame.age_years.to_numpy()+2
    rows=[r for role in ['source_validation','target'] for ref in ['raw','style']
        for r in paired_comparison(frame,values,values,role,ref)]
    assert len(rows)==8
    assert [(r['reference'],r['population'],r['metric']) for r in rows if r['role']=='primary']==[('raw','target','macro_mae')]
    assert all(r['candidate_minus_control']==r['conditional_ci95_low']==r['conditional_ci95_high']==0 for r in rows)


def test_training_only_tensor_audit_is_reproducible_and_restores_caller_rng(images):
    frame,root=images
    rows=pd.concat([frame.assign(sample_id=f'synthetic-{b}-{i}',age_bin=b,source='iium',cv_fold=1)
        for b in ['0–10','10–18','18–30','30–45','45–60','60+'] for i in range(2)],ignore_index=True)
    state=torch.get_rng_state()
    first=preprocessing_audit(rows,root,{'seed':20260903})
    assert torch.equal(state,torch.get_rng_state())
    torch.rand(3);state=torch.get_rng_state()
    assert first==preprocessing_audit(rows,root,{'seed':20260903})
    assert torch.equal(state,torch.get_rng_state()) and first['notebook_pixel_parity']


def test_dataset_rejects_paths_outside_root(images):
    frame,root=images
    frame['image_path']='../outside.png'
    with pytest.raises(ValueError,match='root'):NormalizedDataset(frame,root,'dualview_320',False)[0]
