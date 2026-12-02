"""Verify generated attention, parameter parity, gradients and the exact causal mask."""
from argparse import ArgumentParser
from copy import deepcopy
import json
from math import sqrt
from pathlib import Path

import torch
from torch import nn
from torch.nn.attention import SDPBackend, sdpa_kernel

from context_qk import CELLS, FixedCausalQK


def oracle(op,x):
    q,k,v=op.conditioned(*op.projections(x))
    scores=q@k.transpose(-1,-2)/sqrt(q.size(-1))
    t=x.shape[1]
    future=torch.ones((t,t),dtype=torch.bool,device=x.device).triu(1)
    w=scores.masked_fill(future,float('-inf')).softmax(-1)
    h=w@v
    return op.original.out_proj(h.transpose(1,2).reshape_as(x))


def outputs_and_grads(fn,x,params):
    z=x.detach().clone().requires_grad_()
    y=fn(z)
    direction=torch.linspace(-.2,.3,steps=y.numel()).reshape_as(y)
    (inp,*weights)=torch.autograd.grad((y*direction).sum(),(z,*params))
    return y.detach(),inp,weights


def differences(a,b):
    x1=[a[0],a[1],*a[2]]
    x2=[b[0],b[1],*b[2]]
    pairs=list(zip(x1,x2,strict=True))
    assert all(torch.isfinite(x).all() and torch.isfinite(y).all() for x,y in pairs)
    return max(float((x-y).abs().max()) for x,y in pairs)


def same_bits(a,b):
    return a.dtype==b.dtype and a.shape==b.shape and torch.equal(a.contiguous().view(torch.uint8),b.contiguous().view(torch.uint8))


def run():
    torch.manual_seed(229071)
    torch.set_num_threads(1)
    mha=nn.MultiheadAttention(64,4,batch_first=True,dropout=0.0)
    base={n:p.detach().clone() for n,p in mha.named_parameters()}
    x=torch.randn(3,12,64)
    causal=torch.ones((12,12),dtype=torch.bool).triu(1)
    suffix=x.clone(); suffix[:,8:]*=-7
    prefix=x.clone(); prefix[:,0]+=torch.arange(64)*.02
    records={}
    for name,flags in CELLS.items():
        op=FixedCausalQK(deepcopy(mha),name)
        assert len(base)==len(list(op.parameters())) and all(torch.equal(base[n],w) for n,w in op.original.named_parameters())
        exact=tuple(op.parameters())
        run=lambda z:op(z,z,z,attn_mask=causal)[0]
        with sdpa_kernel(SDPBackend.MATH):
            actual=outputs_and_grads(run,x,exact)
            formula=outputs_and_grads(lambda z:oracle(op,z),x,exact)
            err=differences(actual,formula)
            assert err<2e-6, (name,err)
            p,s=run(prefix),run(suffix)
            assert same_bits(actual[0][:,:8],s[:,:8]) and not same_bits(actual[0][:,:8],p[:,:8])
            if name=='identity':
                stock=outputs_and_grads(lambda z:mha(z,z,z,attn_mask=causal,need_weights=False)[0],x,tuple(mha.parameters()))
                assert differences(actual,stock)<2e-6
        q,k,v=(t.detach() for t in op.projections(x))
        raw=tuple(t.to(torch.bfloat16) for t in (q,k,v))
        replaced=op.conditioned(*raw)
        norm_err=[]
        for active,z,y in zip((*flags,False),raw,replaced,strict=True):
            if not active:
                assert same_bits(z,y)
                continue
            assert not torch.equal(z,y)
            n0,n1=(torch.linalg.vector_norm(a.float(),dim=-1) for a in (z,y))
            norm_err.append(float(((n1-n0).abs()/n0.clamp_min(1e-8)).max()))
        assert max(norm_err,default=0.)<.01
        records[name]={'value_and_untreated_legs_exact':True,'bitwise_future_mutation_isolated':True,
                       'visible_past_mutation_changes_prefix':True,
                       'max_absolute_explicit_forward_gradient_delta':err,
                       'max_relative_bf16_post_cast_head_norm_delta':max(norm_err,default=0.)}
    return {'passed':True,'device':'CPU','sdp_backend':'math','generated_only':True,
            'same_parameters_and_initial_values_in_all_cells':True,'identity_matches_historical_mha_within_fixture_tolerance':True,
            'cells':records,'source_or_weights_opened':False,'torch_version':torch.__version__}


if __name__=='__main__':
    p=ArgumentParser(description=__doc__)
    p.add_argument('output',type=Path)
    args=p.parse_args()
    with args.output.open('x') as stream:
        json.dump(run(),stream,indent=2,sort_keys=True,allow_nan=False)
        stream.write('\n')
