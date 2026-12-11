"""Mask exact older content keys without removing the protected first key."""
from contextlib import contextmanager

import torch
from native_qkv import project

BOUNDARY = 64
ARMS = ("native", "embedding", "successor", "random")


def causal_mask(hidden, selected):
    b, length, _ = hidden.shape
    position = torch.arange(length, device=hidden.device)
    causal = position[None, :] <= position[:, None]
    heads = selected.shape[1] if selected is not None else 1
    legal = causal[None, None].expand(b, heads, -1, -1).clone()
    if selected is not None:
        recent = legal[:, :, BOUNDARY:, :BOUNDARY]
        recent.fill_(False)
        recent[..., 0] = True
        recent.scatter_(-1, selected, True)
    return hidden.new_zeros(legal.shape).masked_fill(~legal, torch.finfo(hidden.dtype).min)


def ranked(model, seq, arm, budget):
    if arm not in ("embedding", "successor"):
        return None
    hidden = model.model.embed_tokens(seq).float()
    x = torch.nn.functional.normalize(hidden, dim=-1)
    old = x[:, 1:BOUNDARY] if arm == "embedding" else x[:, :BOUNDARY-1]
    dots = x[:, BOUNDARY:] @ old.transpose(-1,-2)
    return dots.topk(budget, dim=-1).indices[:, None] + 1


def random_keys(model, seq, budget, seed):
    generator = torch.Generator(device=seq.device).manual_seed(seed)
    shape = (len(seq), model.config.num_attention_heads, 1, budget)
    r = torch.rand(shape, device=seq.device, generator=generator)
    ends = torch.arange(budget+1,device=seq.device).mul(BOUNDARY-1).div(budget, rounding_mode="floor")
    p = (r*ends.diff()).long() + ends[:-1] + 1
    return p.expand(-1,-1,seq.shape[1]-BOUNDARY,-1)


@contextmanager
def content_policy(model, seq, arm, budget, seed=92111):
    assert seq.shape[-1] == 320
    assert arm in (*ARMS, "none", "all")
    fixed = ranked(model, seq, arm, budget)
    if arm == "random":
        fixed = random_keys(model, seq, budget, seed)
    if arm == "none":
        fixed = torch.empty((len(seq),1,seq.shape[1]-BOUNDARY,0),
                            device=seq.device,dtype=torch.long)
    cached = None
    handles = []

    def pre(attn, args, kwargs):
        nonlocal cached
        hidden = args[0] if args else kwargs["hidden_states"]
        if arm == "native":
            query,key,_ = project(attn, hidden, kwargs["position_embeddings"])
            score = query[:, :, BOUNDARY:].float() @ key[:, :, 1:BOUNDARY].float().transpose(-1,-2)
            chosen = score.topk(budget,dim=-1).indices + 1
            mask = causal_mask(hidden,chosen)
        else:
            if cached is None:
                cached = causal_mask(hidden,fixed)
            mask = cached
        return args,{**kwargs,"attention_mask":mask}

    try:
        for block in model.model.layers:
            handles.append(block.self_attn.register_forward_pre_hook(pre,with_kwargs=True))
        yield
    finally:
        for handle in handles:
            handle.remove()
