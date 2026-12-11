import ast
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image
import pytest
import torch
from torch import nn
import yaml

from dental_age.representation import CROP, DualViewModel, RepresentationDataset, content_bbox, crop_bbox, letterbox, views
import dental_age.representation_study as study
from dental_age.provenance import file_hash
from dental_age.training import DentalDataset, transforms


def test_letterbox_preserves_geometry_and_centers_black_padding():
    image=Image.new('RGB',(40,20),(255,255,255))
    result=np.asarray(letterbox(image,40,40))
    assert result.shape==(40,40,3)
    assert (result[:10]==0).all() and (result[30:]==0).all()
    assert (result[10:30]==255).all()


def test_content_crop_is_label_free_bounded_and_has_black_fallback():
    array=np.zeros((100,200,3),dtype=np.uint8);array[10:90,20:180]=100
    image=Image.fromarray(array)
    assert content_bbox(image)==(20,10,180,90)
    x0,y0,x1,y1=crop_bbox(image)
    assert (x0,y0,x1,y1)==(26,24,174,84)
    black=Image.new('RGB',(100,50))
    assert content_bbox(black)==(0,0,100,50)
    assert all(0<=v<=100 for v in crop_bbox(black))
    with pytest.raises(ValueError):crop_bbox(Image.new('RGB',(1,10)))


@pytest.mark.parametrize('variant,shape,count',[('stretch_256',(512,256),1),('letterbox_256',(512,256),1),('letterbox_320',(640,320),1),('dualview_320',(640,320),2)])
def test_view_registry_has_frozen_sizes(variant,shape,count):
    result=views(Image.new('RGB',(300,180),'gray'),variant)
    assert len(result)==count and all(v.size==shape for v in result)


def dataset(tmp_path):
    image=Image.fromarray(np.random.default_rng(4).integers(0,256,size=(120,220,3),dtype=np.uint8))
    image.save(tmp_path/'synthetic.png')
    frame=pd.DataFrame({'sample_id':['synthetic'],'image_path':['synthetic.png'],'age_years':[25.]})
    return frame


def test_stretch_matches_old_dataset_and_dual_global_preserves_single_rng_stream(tmp_path):
    frame=dataset(tmp_path)
    old=DentalDataset(frame,tmp_path,transforms({'height':256,'width':512,'augmentation':'baseline'},True))
    new=RepresentationDataset(frame,tmp_path,'stretch_256',True)
    single=RepresentationDataset(frame,tmp_path,'letterbox_320',True)
    dual=RepresentationDataset(frame,tmp_path,'dualview_320',True)
    torch.manual_seed(20260903);a=old[0]
    torch.manual_seed(20260903);b=new[0]
    assert torch.equal(a['image'],b['image']) and torch.equal(a['age'],b['age'])
    torch.manual_seed(20260903);a=single[0]['image'];after=torch.get_rng_state()
    torch.manual_seed(20260903);b=dual[0]['image'];after_dual=torch.get_rng_state()
    assert b.shape==(2,3,320,640) and torch.equal(a,b[0]) and torch.equal(after,after_dual)


def test_dual_shares_one_backbone_and_uses_declared_minimal_fusion():
    class Backbone(nn.Module):
        def __init__(self):super().__init__();self.linear=nn.Linear(3,4);self.calls=0
        def forward(self,x):self.calls+=1;return self.linear(x.mean(dim=(-1,-2)))
    backbone=Backbone();model=DualViewModel(backbone,4,25.,10.).eval()
    assert model.backbone is backbone and model.head[0].normalized_shape==(12,)
    assert len({id(p) for p in model.parameters()})==len(list(model.parameters()))
    prediction=model(torch.randn(2,2,3,8,8))
    assert backbone.calls==2 and torch.equal(prediction,torch.full((2,),25.))
    with pytest.raises(ValueError):model(torch.randn(2,3,8,8))


def test_epoch_computation_is_identical_to_frozen_low_lr_trainer():
    def loop(path):
        tree=ast.parse(Path(path).read_text())
        return next(n for n in ast.walk(tree) if isinstance(n,ast.For) and isinstance(n.target,ast.Name) and n.target.id=='epoch')
    assert ast.dump(loop('src/dental_age/representation_training.py'))==ast.dump(loop('src/dental_age/convnext_lr_training.py'))


@pytest.mark.parametrize('change',['seed','variants','crop','batch','source'])
def test_protocol_guard_rejects_scientific_expansion(tmp_path,monkeypatch,change):
    spec=yaml.safe_load(Path('configs/representation-screen.yaml').read_text())
    for key in ['parent_followup','historical_reference']:
        p=tmp_path/key;p.write_text('{}');spec[key]=str(p);spec[key+'_sha256']=file_hash(p)
    source=tmp_path/'source.py';source.write_text('original');spec['source_sha256']={str(source):file_hash(source)}
    monkeypatch.setattr(study,'verify_followup',lambda _:({},{}))
    monkeypatch.setattr(study,'followup_config',lambda *_:{'training':spec['training']})
    if change=='seed':spec['seed']+=1
    elif change=='variants':spec['variants'].append('extra')
    elif change=='crop':spec['crop']['y_top']=.4
    elif change=='batch':spec['training']['batch_size']=8
    else:source.write_text('changed')
    p=tmp_path/'spec.yaml';p.write_text(yaml.safe_dump(spec))
    with pytest.raises(ValueError):study.verify_spec(p,False)
