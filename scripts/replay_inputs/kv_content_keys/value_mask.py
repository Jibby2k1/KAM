"""Retain older keys by their projected or exact local value contribution."""
from contextlib import contextmanager

import torch

from content_mask import BOUNDARY, causal_mask
from native_qkv import project


def targets(q,k,v,scale):
    positions=torch.arange(k.shape[-2],device=k.device)
    valid=positions[None,:]<=positions[BOUNDARY:,None]
    scores=(q[:,:,BOUNDARY:] @ k.transpose(-1,-2))*scale
    scores=scores.masked_fill(~valid,-torch.inf)
    raw=torch.exp(scores-scores.amax(-1,keepdim=True))
    old=raw[...,1:BOUNDARY]
    older=v[:,:,1:BOUNDARY]
    mass=raw.sum(-1,keepdim=True)
    full=(raw @ v)/mass
    present=raw.masked_fill(((positions>=1)&(positions<BOUNDARY)),0.)
    base_mass=present.sum(-1,keepdim=True)
    return old, older, mass, full, base_mass, present@v


def choose(weights,values,total,full,mass,weighted,arm,budget):
    current=weighted/mass
    baseline_error=(full-current).square().sum(-1)
    available=torch.ones_like(weights,dtype=torch.bool)
    retained=[]
    norms=values.square().sum(-1).unsqueeze(-2)
    steps=budget if arm=="greedy" else 1
    for _ in range(steps):
        current=weighted/mass
        error=current-full
        fraction=weights/(mass+weights)
        inner=error@values.transpose(-1,-2)-(error*current).sum(-1,keepdim=True)
        improvement=-2*fraction*inner
        if arm=="greedy":
            distance=(norms+current.square().sum(-1,keepdim=True)
                      -2*(current@values.transpose(-1,-2))).clamp_min(0.)
            improvement=improvement-fraction.square()*distance
        chosen=improvement.masked_fill(~available,-torch.inf).topk(
            1 if arm=="greedy" else budget,dim=-1).indices
        available.scatter_(-1,chosen,False)
        retained.append(chosen)
        if arm=="greedy":
            chosen_mass=weights.gather(-1,chosen)
            vals=values.gather(2,chosen.expand(-1,-1,-1,values.shape[-1]))
            weighted=weighted+chosen_mass*vals
            mass=mass+chosen_mass
    indices=torch.cat(retained,-1)
    if arm!="greedy":
        selection=(~available)*weights
        weighted=weighted+selection@values
        mass=mass+selection.sum(-1,keepdim=True)
    final_error=(weighted/mass-full).square().sum(-1)
    return indices+1, baseline_error, final_error, (mass/total).squeeze(-1)


def native_pick(inputs, score, budget):
    weights,values,total,full,mass,weighted=inputs
    indices=score.topk(budget,dim=-1).indices
    chosen=torch.zeros_like(weights).scatter_(-1,indices,weights.gather(-1,indices))
    before=(weighted/mass-full).square().sum(-1)
    new_mass=mass+chosen.sum(-1,keepdim=True)
    after=((weighted+chosen@values)/new_mass-full).square().sum(-1)
    return indices+1,before,after,(new_mass/total).squeeze(-1)


@contextmanager
def value_policy(model,arm,budget,stats):
    handles=[]

    def attach(index):
        def pre(attn,args,kwargs):
            hidden=args[0] if args else kwargs["hidden_states"]
            q,k,v=project(attn,hidden,kwargs["position_embeddings"])
            inputs=targets(q.float(),k.float(),v.float(),attn.scaling)
            if arm=="native":
                scores=q[:,:,BOUNDARY:].float()@k[:,:,1:BOUNDARY].float().transpose(-1,-2)
                chosen,before,after,mass=native_pick(inputs,scores,budget)
            else:
                chosen,before,after,mass=choose(*inputs,arm,budget)
            stats[index]+=torch.stack((before.mean(),after.mean(),mass.mean())).double()
            return args,{**kwargs,"attention_mask":causal_mask(hidden,chosen)}
        return pre

    try:
        for i,block in enumerate(model.model.layers):
            handles.append(block.self_attn.register_forward_pre_hook(attach(i),with_kwargs=True))
        yield
    finally:
        for handle in handles:
            handle.remove()
