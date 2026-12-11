"""Private training-only geometry contact sheets and exact control-input parity."""
import argparse
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"src"))
import numpy as np
from PIL import Image, ImageDraw
import torch

from dental_age.data import load_development
from dental_age.pixel_cache import PixelCache
from dental_age.provenance import environment, file_hash, git_state, utc_now, write_json
from dental_age.representation import RepresentationDataset, content_bbox, crop_bbox, views
from dental_age.representation_study import validate_control, verify_spec
from dental_age.training import DentalDataset, transforms


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--spec',default='configs/representation-screen.yaml')
    args=parser.parse_args()
    torch.set_num_threads(4)
    spec,original=verify_spec(args.spec,False)
    if git_state()['dirty']: raise SystemExit('Commit geometry sources before audit')
    directory=Path('artifacts/representation-geometry-audit-v1')
    directory.mkdir(exist_ok=False)
    frame,root,_=load_development(original['data']['prepared_dir'])
    control=validate_control(args.spec,frame,False)
    train=frame.loc[frame.cv_fold!=0].copy().reset_index(drop=True)
    cache=PixelCache(original['execution']['pixel_cache'],frame,original['image'])
    old=DentalDataset(train,root,transforms(original['image'],True),cache=cache)
    new=RepresentationDataset(train,root,'stretch_256',True)
    low=RepresentationDataset(train,root,'letterbox_320',True)
    dual=RepresentationDataset(train,root,'dualview_320',True)
    for index in range(120):
        torch.manual_seed(spec['seed']+index)
        a=old[index]
        torch.manual_seed(spec['seed']+index)
        b=new[index]
        assert a['sample_id']==b['sample_id'] and torch.equal(a['age'],b['age']) and torch.equal(a['image'],b['image'])
    for index in range(12):
        torch.manual_seed(spec['seed']+index)
        a=low[index]['image']; after=torch.get_rng_state()
        torch.manual_seed(spec['seed']+index)
        b=dual[index]['image']; after_dual=torch.get_rng_state()
        assert torch.equal(a,b[0]) and torch.equal(after,after_dual)
    examples=[]
    for site in ['fkg_ub','iium']:
        part=train.loc[train.source==site].copy()
        geometries=[]
        for row in part.itertuples():
            with Image.open(root/row.image_path) as im:
                geometries.append((im.width/im.height,row.sample_id))
        ordered=sorted(geometries)
        ids=[ordered[int(i)][1] for i in np.linspace(0,len(ordered)-1,8)]
        sheet=Image.new('RGB',(2000,8*170+55),'white')
        draw=ImageDraw.Draw(sheet)
        for col,label in enumerate(['Original','Stretch 256','Letterbox 256','Letterbox 320','Local dental crop']):
            draw.text((col*400+10,10),f'{site} | {label}',fill='black')
        for index,sid in enumerate(ids):
            row=part.loc[part.sample_id==sid].iloc[0]
            with Image.open(root/row.image_path) as im:
                im=im.convert('RGB')
                prepared=[im,*views(im,'stretch_256'),*views(im,'letterbox_256'),*views(im,'dualview_320')]
                record={'source':site,'sample_id':sid,'image_sha256':row.sha256,'original_size':im.size,
                        'content_bbox':content_bbox(im),'local_bbox':crop_bbox(im)}
                examples.append(record)
                for col,image in enumerate(prepared):
                    image=image.copy();image.thumbnail((390,145))
                    sheet.paste(image,(col*400+(400-image.width)//2,45+index*170))
                draw.text((10,45+index*170+147),f'Example {index+1} | aspect={im.width/im.height:.3f}',fill='black')
        sheet.save(directory/f'{site}-contact-sheet.png')
    write_json(directory/'private-examples.json',examples)
    proof={'created_at':utc_now(),'git':git_state(),'environment':environment(),'source_sha256':spec['source_sha256'],
           'manifest_sha256':file_hash(Path(original['data']['prepared_dir'])/'development.csv'),
           'train_n':len(train),'validation_n':int((frame.cv_fold==0).sum()),'private_training_examples_per_site':8,
           'control':control,'control_augmented_tensor_pairs_bitwise_equal':120,
           'dual_global_tensor_and_rng_pairs_bitwise_equal':12,'radiographs_uploaded':False,
           'visual_review_required_before_launch':True,'all_passed':True}
    write_json('configs/representation-geometry-audit.json',proof)
    print(json.dumps({'proof':'configs/representation-geometry-audit.json','private_sheets':str(directory),
                      'tensor_pairs_equal':120,'dual_rng_pairs_equal':12},indent=2))


if __name__=='__main__':main()
