"""Bounded GPU audit: zero-weight equivalence, real CORAL updates and replay."""
import hashlib
import io

import numpy as np
import torch

from .backbones import StandardizedHuber
from .convnext_lr import grouped_optimizer
from .coral import TargetStream, coral_objective, covariance_loss, require_stateless_backbone
from .style_training import initialize
from .training import seed_everything


def recursive_digest(value):
    h=hashlib.sha256()
    def visit(x):
        if isinstance(x,torch.Tensor):
            x=x.detach().cpu().contiguous()
            h.update(str((str(x.dtype),tuple(x.shape))).encode()+x.numpy().tobytes())
        elif isinstance(x,dict):
            for key in sorted(x,key=str): h.update(str(key).encode()); visit(x[key])
        elif isinstance(x,(tuple,list)):
            for item in x: visit(item)
        else: h.update(repr(x).encode())
    visit(value)
    return h.hexdigest()


def numerical_audit():
    a=np.random.default_rng(20260903).normal(size=(5,7)).astype('float32')
    b=np.random.default_rng(20260903+1).normal(size=(4,7)).astype('float32')
    source=torch.tensor(a,requires_grad=True); target=torch.tensor(b,requires_grad=True)
    value=covariance_loss(source,target)
    expected=np.square(np.cov(a,rowvar=False)-np.cov(b,rowvar=False)).sum()/(4*7**2)
    assert np.isclose(float(value),expected,rtol=2e-6)
    value.backward()
    assert all(t.grad is not None and torch.isfinite(t.grad).all() and t.grad.abs().sum()>0 for t in [source,target])
    return {"independent_numpy_covariance_parity":True,"both_feature_branches_receive_nonzero_finite_gradients":True,
        "covariance_dtype":"float32","normalization":"1/(4*d*d)","views_reduced_by_mean":True}


def gpu_check(recipe,train,adaptation,root,images,ages,device):
    def path(mode):
        seed_everything(recipe["seed"],True)
        model,stats,fingerprint=initialize(recipe,train,device)
        require_stateless_backbone(model)
        optimizer=grouped_optimizer(model,recipe["training"])
        scaler=torch.cuda.amp.GradScaler(enabled=True,init_scale=65536.)
        criterion=StandardizedHuber(stats["std"],5.)
        stream=TargetStream(recipe,adaptation,root,1,device)
        before=recursive_digest(model.backbone.state_dict())
        model.eval()
        with torch.no_grad(): assert torch.equal(model(images),torch.full((len(images),),float(model.age_mean),device=device))
        model.train()
        torch.cuda.reset_peak_memory_stats(device)
        updates,skips=0,0
        ratios=[]
        for step in range(16):
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type="cuda",dtype=torch.float16):
                if mode=="baseline": loss=criterion(model(images),ages)
                else:
                    batch=stream.next()
                    targets=batch["image"].to(device)
                    loss,parts=coral_objective(model,images,ages,targets,stream,criterion,0. if mode=="zero" else .1)
                    if mode=="coral": ratios.append({"age_loss":float(parts[0].detach()),"coral_loss":float(parts[3].detach()),
                        "weighted_coral_to_age_ratio":float((.1*parts[3]/parts[0]).detach())})
            assert torch.isfinite(loss)
            if mode=="coral" and step==0:
                gradient=torch.autograd.grad(parts[3],next(model.backbone.parameters()),retain_graph=True)[0]
                assert torch.isfinite(gradient).all() and gradient.abs().sum()>0
                alignment_gradient_norm=float(gradient.float().norm())
                del gradient
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(),5.)
            scale=scaler.get_scale(); scaler.step(optimizer); scaler.update()
            if scaler.get_scale()<scale: skips+=1
            else: updates+=1
            if mode!="baseline": del targets,parts
            del loss
            if updates>=2: break
        assert updates>=2 and all(torch.isfinite(p).all() for p in model.parameters())
        changed=before!=recursive_digest(model.backbone.state_dict())
        snapshot=recursive_digest({"model":model.state_dict(),"optimizer":optimizer.state_dict(),"scaler":scaler.state_dict(),
            "cpu_rng":torch.get_rng_state(),"cuda_rng":torch.cuda.get_rng_state_all()})
        model.eval()
        with torch.no_grad(): reference=model(images[:1]).clone()
        buffer=io.BytesIO(); torch.save({n:t.detach().cpu() for n,t in model.state_dict().items()},buffer); buffer.seek(0)
        model.load_state_dict(torch.load(buffer,map_location='cpu'),strict=True)
        with torch.no_grad(): assert torch.equal(reference,model(images[:1]))
        result={"successful_updates":updates,"amp_skips":skips,"snapshot_sha256":snapshot,
            "peak_allocated_bytes":torch.cuda.max_memory_allocated(device),"backbone_changed":changed,
            "loss_components":ratios,"alignment_backbone_gradient_norm":alignment_gradient_norm if mode=="coral" else None}
        del model,optimizer,scaler,criterion,stream,reference,buffer
        torch.cuda.empty_cache()
        return result,stats,fingerprint
    baseline,stats,fingerprint=path('baseline')
    zero,_,_=path('zero')
    assert baseline['snapshot_sha256']==zero['snapshot_sha256']
    coral,_,_=path('coral')
    assert coral['snapshot_sha256']!=baseline['snapshot_sha256'] and coral['backbone_changed']
    return {"batch_size":len(images),"target_batch_size":8,"zero_weight_bitwise_parity":True,
        "nonzero_coral_updates_backbone":True,"serialized_replay_bitwise_equal":True,
        "source_mean_initialization":True,"no_batchnorm_or_backbone_buffers":True,
        "baseline":baseline,"zero_weight":zero,"coral":coral},stats,fingerprint
