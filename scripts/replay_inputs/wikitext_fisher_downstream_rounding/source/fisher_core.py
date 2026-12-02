"""Exact finite-angle namespace, centered predictive arithmetic and first-layer capture."""
from contextlib import contextmanager
from math import cos,sin
from types import MethodType

import torch
from torch.nn import functional as F

from context_qk import norm_preserving_silu


def need(x,s):
    if not x:
        raise ValueError(s)


def edits(raw,active,rand,theta):
    """One tangent toward SiLU, one fixed Rademacher tangent, matched at native."""
    with torch.autocast(device_type=raw.device.type,enabled=False):
        k=active.float()
        shape=norm_preserving_silu(raw).float()
        direction=shape-raw.float()
        radial=torch.linalg.vector_norm(k,dim=-1,keepdim=True)
        nhat=k/radial.clamp_min(1e-8)
        basis=[]; sizes=[]
        for one in (direction,rand.float()):
            tangent=one-(one*nhat).sum(-1,keepdim=True)*nhat
            norm=torch.linalg.vector_norm(tangent,dim=-1,keepdim=True)
            basis.append(tangent/norm.clamp_min(1e-8))
            sizes.append(norm)
        okay=(radial>1e-8)&(sizes[0]>1e-8)&(sizes[1]>1e-8)
        operands={}
        stats={'admissible':int(okay.sum()),'total':okay.numel(),'max_relative_norm_error':0.,
               'max_radians_error':0.,'mean_achieved_radians':{}}
        if stats['admissible']>0:
            for name,d in zip(('shape','random'),basis,strict=True):
                for label,sign in (('plus',1),('minus',-1)):
                    out=torch.where(okay,cos(theta)*k+sign*sin(theta)*radial*d,k).to(active.dtype)
                    key=f'{name}/{label}'
                    operands[key]=out
                    z=out.float()
                    n=torch.linalg.vector_norm(z,dim=-1,keepdim=True)
                    zhat=z/n.clamp_min(1e-8)
                    # atan2 of perpendicular and axial components is more stable
                    # than acos near zero angle and handles actual BF16 coordinates.
                    axial=(zhat*nhat).sum(-1,keepdim=True)
                    orth=torch.linalg.vector_norm(zhat-axial*nhat,dim=-1,keepdim=True)
                    angle=torch.atan2(orth,axial)[okay]
                    stats['max_relative_norm_error']=max(stats['max_relative_norm_error'],
                        float(((n-radial).abs()/radial.clamp_min(1e-8))[okay].max()))
                    stats['max_radians_error']=max(stats['max_radians_error'],float((angle-theta).abs().max()))
                    stats['mean_achieved_radians'][key]=float(angle.mean())
        return operands,stats


def route_probs(q,key,pos):
    with torch.autocast(device_type=q.device.type,enabled=False):
        a=q[:,:,pos,:].float()@key.float().transpose(-2,-1)
        a*=q.shape[-1]**-.5
        valid=torch.arange(key.shape[-2],device=q.device)[None,:]<=pos[:,None]
        probs=torch.softmax(a.masked_fill(~valid,float('-inf')),dim=-1)
        return probs


def tv(a,b):
    return .5*(a.double()-b.double()).abs().sum(dim=-1)


def predict(f0,zp,zm,truth,theta):
    """FP64 arithmetic for BF16 logits. One returned scalar per row/token."""
    double=(z.double() for z in (f0,zp,zm))
    x,p,m=(z-z[..., :1] for z in double)
    logbase=F.log_softmax(x,dim=-1); weights=logbase.exp()
    h=(p-m)/(2*theta)
    centered=h-(h*weights).sum(-1,keepdim=True)
    fisher=(weights*centered.square()).sum(-1)

    def kl(z):
        move=z-x
        relative=move-(weights*move).sum(-1,keepdim=True)
        # Centering makes the exact linear term zero. Remove it explicitly to
        # keep the small-angle quadratic independent of softmax normalization
        # roundoff. Retain logsumexp at larger common-shift-free distances.
        short=relative.clamp(-.5,.5)
        near=torch.log1p((weights*(torch.expm1(short)-short)).sum(-1))
        broad=torch.logsumexp(logbase+relative,dim=-1)
        return torch.where(relative.abs().amax(-1)<=.5,near,broad).clamp_min(0)

    def nll(z):
        return -F.log_softmax(z,dim=-1).gather(-1,truth[...,None]).squeeze(-1)

    kp,km=kl(p),kl(m)
    return {'predictive_fisher':fisher,'curvature_2kl_over_theta2':(kp+km)/(theta*theta),
            'mean_pm_predictive_kl':.5*(kp+km),'plus_kl':kp,'minus_kl':km,
            'plus_nll':nll(p),'minus_nll':nll(m),'baseline_nll':nll(x),'signed_nll_benefit':.5*(nll(m)-nll(p))}


@contextmanager
def capture(net,positions,replacement):
    unit=net.blocks[0].attn
    original=unit.conditioned
    seen={}

    def call(_,q,k,v):
        actual=original(q,k,v)
        need(len(seen)==0 and len(actual)==3,'Expected single first-layer key event')
        f0=actual[1]
        use=f0
        if isinstance(replacement,torch.Tensor):
            need(replacement.shape==k.shape and replacement.dtype==k.dtype,'Wrong intervention geometry')
            use=replacement
        elif replacement=='identity-bypass':
            use=k
        elif replacement=='no-op':
            seen['key_raw'],seen['key_native']=k,f0
        seen['attention']=route_probs(actual[0],use,positions)
        return actual[0],use,actual[2]

    need('conditioned' not in unit.__dict__,'Unexpected preexisting forward hook')
    unit.conditioned=MethodType(call,unit)
    try:
        yield seen
    finally:
        del unit.conditioned


def forward(net,x,pos,choice='bare'):
    use_cuda=x.device.type=='cuda'
    with torch.inference_mode(),torch.autocast(device_type=x.device.type,dtype=torch.bfloat16,enabled=use_cuda):
        if isinstance(choice,str) and choice=='bare':
            return net(x)[:,pos,:],{}
        with capture(net,pos,choice) as seen:
            v=net(x)[:,pos,:]
        need('attention' in seen and bool(torch.isfinite(v).all()),'Missing finite original scores or first-layer capture')
        return v,seen
