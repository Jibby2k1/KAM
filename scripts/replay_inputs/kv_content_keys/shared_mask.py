"""Compare per-head and shared key allocations for exact retained content."""
from contextlib import contextmanager

import torch

from content_mask import BOUNDARY,causal_mask
from native_qkv import project


def choices(q,k,scale,arm,budget):
    q=q[:,:,BOUNDARY:].float()
    k=k.float()
    recent=q.shape[-2]
    if arm=="headwise":
        raw=q@k[:,:,1:BOUNDARY].transpose(-1,-2)
        return raw.topk(budget,dim=-1).indices+1
    if arm=="static":
        q=q[:,:,:1]
    pos=torch.arange(k.shape[-2],device=k.device)
    causal=pos[None,:]<=pos[BOUNDARY:BOUNDARY+q.shape[-2],None]
    scores=((q@k.transpose(-1,-2))*scale).masked_fill(~causal,-torch.inf)
    probabilities=scores.softmax(-1)[...,1:BOUNDARY]
    b,h,t,k=probabilities.shape
    groups=h//4 if arm=="group4" else 1
    grouped=probabilities.reshape(b,groups,h//groups,t,k).mean(2)
    selected=grouped.topk(budget,dim=-1).indices+1
    return selected.repeat_interleave(h//groups,dim=1).expand(-1,-1,recent,-1)


@contextmanager
def shared_policy(model,arm,budget,stats):
    handles=[]

    def attach(index):
        def pre(attn,args,kwargs):
            hidden=args[0] if args else kwargs["hidden_states"]
            q,k,_=project(attn,hidden,kwargs["position_embeddings"])
            selected=choices(q,k,attn.scaling,arm,budget)
            selected_set=torch.zeros((*selected.shape[:-1],BOUNDARY),dtype=torch.bool,
                                     device=hidden.device)
            selected_set.scatter_(-1,selected,True)
            union=selected_set.any(dim=1)
            count=union.sum(-1)
            stats[index,:,0]=count.float().mean(-1)
            stats[index,:,1]=union.any(dim=1).sum(-1).float()
            return args,{**kwargs,"attention_mask":causal_mask(hidden,selected)}
        return pre

    try:
        for j,block in enumerate(model.model.layers):
            handles.append(block.self_attn.register_forward_pre_hook(attach(j),with_kwargs=True))
        yield
    finally:
        for handle in handles:
            handle.remove()
