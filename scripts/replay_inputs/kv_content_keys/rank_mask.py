"""Select exact older values with frozen lower-dimensional query-key scores."""
from contextlib import contextmanager

from content_mask import BOUNDARY,causal_mask
from native_qkv import project


@contextmanager
def rank_policy(model,base,rank,budget):
    handles=[]
    q_all,k_all=base

    def attach(index):
        a=q_all[index,...,:rank]
        b=k_all[index,...,:rank]

        def pre(attn,args,kwargs):
            hidden=args[0] if args else kwargs["hidden_states"]
            q,k,_=project(attn,hidden,kwargs["position_embeddings"])
            q=q[:,:,BOUNDARY:]@a
            k=k[:,:,1:BOUNDARY]@b
            choice=(q@k.transpose(-1,-2)).topk(budget,dim=-1).indices+1
            return args,{**kwargs,"attention_mask":causal_mask(hidden,choice)}
        return pre

    try:
        for i,block in enumerate(model.model.layers):
            handles.append(block.self_attn.register_forward_pre_hook(attach(i),with_kwargs=True))
        yield
    finally:
        for handle in handles:
            handle.remove()
