"""Native language-model loss, class auxiliary losses and virtual Adam steps."""
import copy
import torch
from torch.nn import functional as F

PAIRS=(('native','stopped'),('shared','shuffled'),('event','conditional'))
AGES=(0,8,32,128)
PROBES=('shared','stopped','shuffled')

def shuffle_targets(hit,m,width,valid):
    # No sorting by labels. In one bin the predecessor of the first item is the last.
    bins=(10*m.detach()).long().clamp_max(9) + 10*width.clamp_min(1).double().log2().floor().long()
    bins=torch.where(valid,bins,-1)
    order=bins.argsort(stable=True)
    _,sizes=torch.unique_consecutive(bins[order],return_counts=True)
    index=torch.arange(len(hit),device=m.device)
    prev=index-1
    ends=sizes.cumsum(0)
    prev[ends-sizes]=ends-1
    src=order[prev][order.argsort()]
    assert torch.equal(bins,bins[src])
    return torch.where(valid,hit[src],hit)

def terms(native,gold,support,state,head,arm):
    assert native.dtype==torch.float64 and support.dtype==torch.bool
    hit=support.gather(1,gold[:,None]).flatten()
    width=support.sum(1)
    valid=(width>0)&(width<support.size(1))
    mass=(native*support).sum(1)
    outside=(native*(~support)).sum(1)
    event=-torch.where(hit,mass,outside).log()
    event=torch.where(valid,event,0.)
    token=-native.gather(1,gold[:,None]).flatten().log()
    conditional=token-event
    detached_mass=torch.where(valid,mass.detach(),.5)
    detached_other=torch.where(valid,outside.detach(),.5)
    logit=(detached_mass.log()-detached_other.log())
    if arm=='stopped':
        state=state.detach()
    score=state.float()@head[:-1]+head[-1]
    label=shuffle_targets(hit,mass,width,valid) if arm=='shuffled' else hit
    probe=F.binary_cross_entropy_with_logits(logit+score.double(),label.double(),reduction='none')
    probe=torch.where(valid,probe,0.)
    extra={'native':None,'event':event,'conditional':conditional,**{k:probe for k in PROBES}}[arm]
    token=token.mean()
    return dict(native=token,event=event.mean(),conditional=conditional.mean(),
                probe=probe.mean(),total=token if extra is None else token+extra.mean(),
                valid=valid.sum(),changed=(label!=hit).sum(),hits=hit.sum(),n=len(hit))

def virtual_adam(params,body,gradients):
    # Optimize cloned weights and moments. Never overwrite the model's live state.
    cloned=[torch.nn.Parameter(p.detach().clone()) for p in params]
    opt=torch.optim.AdamW(cloned)
    opt.load_state_dict(copy.deepcopy(body.state_dict()))
    for v,g in zip(cloned,gradients,strict=True):
        if g is not None:
            v.grad=g.detach().clone()
    torch.nn.utils.clip_grad_norm_(cloned,1.,error_if_nonfinite=True)
    opt.step()
    return [v.detach().clone() for v in cloned]

def probe_step(params,body,train,guard):
    t=train()
    def grad(v):
        return torch.autograd.grad(v,params,allow_unused=True,retain_graph=True)
    e,c=grad(t['event']),grad(t['conditional'])
    native=virtual_adam(params,body,grad(t['native']))
    joint=virtual_adam(params,body,grad(t['total']))
    before=guard()
    monitor=grad(before)
    with torch.no_grad():
        saved=[p.detach().clone() for p in params]
        diag=torch.zeros(7,dtype=torch.double,device=params[0].device)
        beta=body.param_groups[0]['betas'][1]
        eps=body.param_groups[0]['eps']
        for p,a,b,u,v,w in zip(params,e,c,native,joint,monitor,strict=True):
            if a is not None and b is not None:
                s=body.state[p]
                denom=(s['exp_avg_sq'].double()/(1-beta**float(s['step']))).sqrt()+eps
                x,y=a.double(),b.double()
                diag+=torch.stack([(x*y).sum(),x.square().sum(),y.square().sum(),
                                   (x*y/denom).sum(),(x.square()/denom).sum(),(y.square()/denom).sum(),
                                   torch.zeros((),device=x.device,dtype=x.dtype)])
            if w is not None:
                diag[-1]+=((v.double()-u.double())*w.double()).sum()
        try:
            for p,d in zip(params,native,strict=True):
                p.copy_(d)
            left=float(guard())
            for p,d in zip(params,joint,strict=True):
                p.copy_(d)
            right=float(guard())
        finally:
            for p,d in zip(params,saved,strict=True):
                p.copy_(d)
        a,b,c,d,e,f,prediction=diag.tolist()
        return dict(dot=a,cos=a/(b*c)**.5,adam_dot=d,adam_cos=d/(e*f)**.5,
                    native_guard=left,joint_guard=right,actual=right-left,predicted=prediction,
                    before=float(before),event_norm=b**.5,conditional_norm=c**.5)
