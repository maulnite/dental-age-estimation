"""Training-only A100 geometry/model/optimizer/restore checks; no validation ranking."""
import argparse
import gc
import json
from pathlib import Path
import subprocess
import sys
import time

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader

from dental_age.backbones import build_backbone, StandardizedHuber
from dental_age.convnext_lr import grouped_optimizer
from dental_age.data import load_development
from dental_age.provenance import environment,file_hash,git_state,utc_now,write_json
from dental_age.representation import RepresentationDataset,build_representation,VARIANTS
from dental_age.representation_study import verify_spec,variant_config
from dental_age.tracking import start_run,log_files
from dental_age.training import seed_everything


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--spec',default='configs/representation-screen.yaml')
    args=parser.parse_args()
    spec,original=verify_spec(args.spec,False)
    if git_state()['dirty']:raise SystemExit('Preflight needs committed sources')
    directory=Path('runs/representation-preflight-v1');directory.mkdir(exist_ok=False)
    frame,root,_=load_development(original['data']['prepared_dir'])
    train=frame.loc[frame.cv_fold!=0].copy()
    standardization={'mean':float(train.age_years.mean()),'std':float(train.age_years.std(ddof=1))}
    torch.set_num_threads(4)
    seed_everything(spec['seed'],True)
    old=build_backbone(original['model']['id'],original['model']['weights_manifest'],age_standardization=standardization)
    old_state={k:v.clone() for k,v in old.state_dict().items()};old_rng=torch.get_rng_state()
    del old
    seed_everything(spec['seed'],True)
    candidate=build_representation(variant_config(args.spec,'stretch_256',False),standardization)
    assert all(torch.equal(v,candidate.state_dict()[k]) for k,v in old_state.items())
    assert torch.equal(old_rng,torch.get_rng_state())
    del candidate,old_state;gc.collect()
    torch.cuda.set_per_process_memory_fraction(.20)
    config={'tracking':{**original['tracking'],'group':spec['name']},'seed':spec['seed'],'scope':'representation-training-only-preflight'}
    proof={'created_at':utc_now(),'git':git_state(),'environment':environment(),'source_sha256':spec['source_sha256'],
           'all_passed':False,'stretch_initial_state_and_rng_bitwise_equal':True,'batch_size':16,'seed':spec['seed'],
           'no_validation_scoring':True,'gpu':torch.cuda.get_device_name(),'variants':[]}
    with start_run(config,directory,'preflight','representation-preflight-v1') as run:
        for variant in VARIANTS:
            seed_everything(spec['seed'],True)
            resolved=variant_config(args.spec,variant,False)
            model=build_representation(resolved,standardization).cuda().train()
            before_backbone=next(model.backbone.parameters()).detach().cpu().clone()
            before_head=model.head[-1].weight.detach().cpu().clone()
            optimizer=grouped_optimizer(model,resolved['training'])
            criterion=StandardizedHuber(standardization['std'],5.)
            scaler=torch.cuda.amp.GradScaler(init_scale=65536.)
            dataset=RepresentationDataset(train.iloc[:16],root,variant,True)
            batch=next(iter(DataLoader(dataset,batch_size=16,num_workers=0)))
            x,y=batch['image'].cuda(),batch['age'].cuda()
            successful,attempts,records=0,0,[]
            for size,updates in [(2,1),(8,1),(16,2)]:
                torch.cuda.reset_peak_memory_stats()
                started=time.monotonic();steps=0
                while steps<updates:
                    attempts+=1
                    if attempts>48:raise RuntimeError('Too many AMP skips in preflight')
                    optimizer.zero_grad(set_to_none=True)
                    with torch.autocast('cuda',dtype=torch.float16):
                        prediction=model(x[:size]);loss=criterion(prediction,y[:size])
                    assert torch.isfinite(loss) and torch.isfinite(prediction).all()
                    scaler.scale(loss).backward();scaler.unscale_(optimizer)
                    nn.utils.clip_grad_norm_(model.parameters(),5.)
                    previous=scaler.get_scale();scaler.step(optimizer);scaler.update()
                    if scaler.get_scale()>=previous:steps+=1;successful+=1
                torch.cuda.synchronize()
                records.append({'physical_batch':size,'successful_updates':steps,
                                'seconds':time.monotonic()-started,'peak_allocated_bytes':torch.cuda.max_memory_allocated()})
            assert not torch.equal(before_backbone,next(model.backbone.parameters()).detach().cpu())
            assert not torch.equal(before_head,model.head[-1].weight.detach().cpu())
            assert all(torch.isfinite(p).all() for p in model.parameters())
            model.eval()
            with torch.no_grad(),torch.autocast('cuda',dtype=torch.float16):expected=model(x[:2]).detach().cpu()
            path=directory/'technical-state.pt';torch.save(model.state_dict(),path)
            state=torch.load(path,map_location='cpu')
            model.load_state_dict(state)
            with torch.no_grad(),torch.autocast('cuda',dtype=torch.float16):actual=model(x[:2]).detach().cpu()
            assert torch.equal(expected,actual)
            record={'variant':variant,'successful_updates':successful,'amp_skips':attempts-successful,
                    'parameters':sum(p.numel() for p in model.parameters()),'batch_checks':records,
                    'both_parameter_groups_changed':True,'checkpoint_replay_bitwise_equal':True}
            proof['variants'].append(record)
            print(json.dumps(record),flush=True)
            run.log({'variant_index':len(proof['variants']), 'batch16_peak_gib':records[-1]['peak_allocated_bytes']/2**30})
            del model,optimizer,scaler,x,y,state,loss,prediction;gc.collect();torch.cuda.empty_cache()
        proof['all_passed']=True
        write_json(directory/'preflight.json',proof)
        write_json(directory/'config.json',config)
        names=['preflight.json','config.json']
        write_json(directory/'checksums.json',{n:file_hash(directory/n) for n in names})
        artifact=log_files(run,'representation-preflight-v1','cross-validation',[directory/n for n in names+['checksums.json']],metadata={'scope':config['scope']})
        artifact.wait()
        result={'status':'complete','run_id':run.id,'artifact':artifact.qualified_name,'wandb_url':run.url,'holdout_evaluated':False}
    write_json(directory/'result.json',result)
    with (directory/'cloud-restore.log').open('w') as log:
        subprocess.run([sys.executable,'scripts/restore_run.py',result['run_id']],stdout=log,stderr=subprocess.STDOUT,check=True)
    restored=json.loads((Path('artifacts/restored')/result['run_id']/'RESTORE_VERIFICATION.json').read_text())
    proof.update(remote_restore_sha256_match=restored['all_sha256_match'],run=result)
    write_json('configs/representation-preflight.json',proof)
    print(json.dumps({'all_passed':True,'run_id':result['run_id'],'peak_gib':max(v['batch_checks'][-1]['peak_allocated_bytes'] for v in proof['variants'])/2**30}),flush=True)


if __name__=='__main__':main()
