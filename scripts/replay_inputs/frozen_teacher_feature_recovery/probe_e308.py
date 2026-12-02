"""Frozen fits to the teacher coordinates. Episode response labels are absent here."""
from dataclasses import dataclass
from hashlib import sha256
import math
from time import perf_counter

import torch
from torch import nn

from adaptive_readout import FEATURES
import run_e290 as e290
from source_e308 import seed


def pin(constituents):
    h=sha256()
    for name,tensor in constituents:
        h.update(f'{name}|{tensor.dtype}|{tuple(tensor.shape)}\n'.encode())
        h.update(tensor.detach().contiguous().cpu().numpy().tobytes())
    return h.hexdigest()


def training_schedule(cfg,count):
    k=cfg['silu']
    e290.need(count%k['batch']==0 and count>=k['batch'],'exact decoder batches require divisible fit size')
    generator=torch.Generator(device='cpu').manual_seed(seed(k['tape_domain'],cfg['roles']['fit']['seed'],count))
    epochs=math.ceil(k['updates']*k['batch']/count)
    values=torch.cat([torch.randperm(count,generator=generator) for _ in range(epochs)])
    values=values[:k['updates']*k['batch']].reshape(k['updates'],k['batch'])
    return values,pin([('ordered_probe_batch_schedule',values)])


def support_flat(t):
    return t.flatten(0,1)


def enforce_zero(out,valid):
    return torch.where(valid,out,torch.zeros_like(out))


def covariance(x):
    z=support_flat(x).double()
    centered=z-z.mean(0)
    value=centered.T@centered/len(centered)
    eig=torch.linalg.eigvalsh(value).clamp_min(0).flip(0)
    scale=float(eig[0])
    return {'eigenvalues':eig.tolist(),'relative_rank_cutoff':1e-8,'effective_rank':int((eig>scale*1e-8).sum()),
            'largest_eigenvalue':scale,'variance_sum':float(eig.sum())}


def summarize(pred,target):
    pred,truth=pred.double(),target.double()
    error=(pred-truth).square()
    norm0=truth.square().sum(-1).mean()
    mse=error.sum(-1).mean()
    norm_p,norm_t=pred.norm(dim=-1),truth.norm(dim=-1)
    valid=(norm_p>0)&(norm_t>0)
    cos=None if not valid.any() else float(((pred[valid]*truth[valid]).sum(-1)/(norm_p[valid]*norm_t[valid])).mean())
    e290.need(torch.isfinite(error).all() and norm0>0,'nonfinite or underdefined teacher error')
    return {'mse_squared_euclidean':float(mse),'coordinate_mse':error.flatten(0,1).mean(0).tolist(),
            'teacher_zero_baseline_mse':float(norm0),'teacher_r2_against_zero':float(1-mse/norm0),'mean_cosine_nonzero':cos,
            'cosine_rows':int(valid.sum()),'rows':truth.shape[0]*truth.shape[1],
            'decoded_rms_length':float(pred.square().sum(-1).mean().sqrt()),'decoded_covariance':covariance(pred)}


@dataclass
class Probe:
    mean:torch.Tensor
    sd:torch.Tensor
    affine_w:torch.Tensor
    affine_b:torch.Tensor
    silu:nn.Module
    selected:str

    def transform(self,x):
        return (x.double()-self.mean)/self.sd

    def predict(self,x,valid,method):
        choice=self.selected if method=='selected' else method
        z=self.transform(x)
        if choice=='affine':
            out=z@self.affine_w+self.affine_b
        elif choice=='silu':
            self.silu.eval()
            with torch.no_grad():
                device=self.silu[0].weight.device
                out=self.silu(z.to(device,dtype=torch.float32)).cpu().double()
        else:
            raise ValueError('unknown fitted decoder family')
        return enforce_zero(out,valid)

    def state_pin(self):
        return pin([('mean',self.mean),('sd',self.sd),('affine_weight',self.affine_w),('affine_bias',self.affine_b),
                    *[(name,value) for name,value in self.silu.state_dict().items()]])


def model(cfg,width,checkpoint_seed,device):
    k=cfg['silu']
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed(k['init_domain'],cfg['roles']['fit']['seed'],width,checkpoint_seed))
        m=nn.Sequential(nn.Linear(width,k['hidden']),nn.SiLU(),nn.Linear(k['hidden'],FEATURES))
    return m.to(device)


def affine(cfg,z,target,mask,cal,calt,calmask):
    fit0,goal=support_flat(z),support_flat(target.double())
    keep=mask.reshape(-1)
    fit=fit0[keep]; desired=goal[keep]
    e290.need(len(fit)>=z.shape[-1] and not (goal[~keep]!=0).any(),'closed-form all-zero override changes fit targets')
    m,ymean=fit.mean(0),desired.mean(0)
    delta,dy=fit-m,desired-ymean
    gram=delta.T@delta/len(fit0); rhs=delta.T@dy/len(fit0)
    eye=torch.eye(gram.shape[0],dtype=torch.float64)
    records=[]
    for lam in cfg['affine_ridge']:
        w=torch.linalg.solve(gram+lam*eye,rhs)
        b=ymean-m@w
        predicted=enforce_zero(cal@w+b,calmask)
        error=float((predicted-calt.double()).square().sum(-1).mean())
        e290.need(math.isfinite(error),'nonfinite affine calibration')
        records.append((error,lam,w,b))
    picked=min(records,key=lambda row:(row[0],-row[1]))
    return picked, {str(lam):error for error,lam,_,_ in records}


def fit_probe(cfg,inputs,teacher,valid,cal,calt,calmask,checkpoint_seed,schedule,device,guard=lambda:None):
    e290.need(inputs.device.type==cal.device.type==teacher.device.type=='cpu' and inputs.shape[-1]==cal.shape[-1],
              'fit requires direct frozen CPU feature arrays')
    x=inputs.double()
    mean=support_flat(x).mean(0)
    sd=support_flat(x).std(dim=0,correction=0).clamp_min(cfg['coordinate_sd_floor'])
    z=(x-mean)/sd; v=(cal.double()-mean)/sd
    affine_started=perf_counter()
    (linear_error,lam,w,b),ridge_curve=affine(cfg,z,teacher,valid,v,calt,calmask)
    affine_seconds=perf_counter()-affine_started
    width=z.shape[-1]
    k=cfg['silu']
    shallow=model(cfg,width,checkpoint_seed,device)
    init=pin(list(shallow.state_dict().items()))
    optimize=torch.optim.AdamW(shallow.parameters(),lr=k['lr'],weight_decay=k['weight_decay'],betas=tuple(k['betas']),
                              eps=k['eps'],fused=device=='cuda' and k['cuda_fused'],foreach=False)
    x= support_flat(z).to(device,dtype=torch.float32)
    t= support_flat(teacher).to(device,dtype=torch.float32)
    mask= support_flat(valid).to(device)
    v0= v.to(device,dtype=torch.float32)
    index=schedule.to(device)
    curve={}; candidates=[]
    live=torch.zeros((),dtype=torch.bool,device=device)
    tick=perf_counter()
    for age,idx in enumerate(index,1):
        shallow.train()
        optimize.zero_grad(set_to_none=True)
        output=enforce_zero(shallow(x[idx]),mask[idx])
        loss=(output-t[idx]).square().sum(dim=-1).mean()
        loss.backward()
        optimize.step()
        live.logical_or_(~torch.isfinite(loss.detach()))
        if age in k['ages']:
            e290.need(not bool(live) and len(optimize.state)==len(list(shallow.parameters())) and
                      {int(state['step'].item()) for state in optimize.state.values()}=={age}, 'probe optimizer step mismatch')
            shallow.eval()
            with torch.no_grad():
                predictions=enforce_zero(shallow(v0).cpu().double(),calmask)
                err=float((predictions-calt.double()).square().sum(-1).mean())
            e290.need(math.isfinite(err),'nonfinite SiLU calibration')
            curve[str(age)]=err
            candidates.append((err,age,{name:k.detach().cpu().clone() for name,k in shallow.state_dict().items()}))
            guard()
    picked_error,picked_age,state=min(candidates,key=lambda row:(row[0],row[1]))
    shallow.load_state_dict(state,strict=True)
    shallow.requires_grad_(False).eval()
    picked='affine' if linear_error<=picked_error else 'silu'
    result=Probe(mean,sd,w,b,shallow,picked)
    fit_measure={variant:summarize(result.predict(inputs,valid,variant),teacher) for variant in ('affine','silu','selected')}
    cal_measure={variant:summarize(result.predict(cal,calmask,variant),calt) for variant in ('affine','silu','selected')}
    e290.need(ridge_curve[str(lam)]==cal_measure['affine']['mse_squared_euclidean'] and
              curve[str(picked_age)]==cal_measure['silu']['mse_squared_euclidean'],'calibration readback differs')
    return result, {'input_width':width,'silu_initial_sha256':init,'silu_optimizer_steps':k['updates'],
                    'silu_parameters':sum(p.numel() for p in shallow.parameters()),'probe_selected_tensor_sha256':result.state_pin(),
                    'selected_affine_penalty':lam,'selected_silu_age':picked_age,'selected_family':picked,
                    'calibration_affine_curve':ridge_curve,'calibration_silu_curve':curve,
                    'input_fit_covariance':covariance(inputs),'input_calibration_covariance':covariance(cal),
                    'fit':fit_measure,'calibration':cal_measure,'affine_penalty_grid_wall_seconds':affine_seconds,
                    'silu_fit_and_probe_report_wall_seconds':perf_counter()-tick}
