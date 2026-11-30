#!/usr/bin/env python3
"""Benchmark an indirect-addressed Triton Flash read for mirrored suffixes."""

import argparse
from math import log2, e
from pathlib import Path
from statistics import median
from time import perf_counter

import torch
import triton as tr
import triton.language as tl
from torch.nn import functional as F
from torch.nn.attention import SDPBackend, sdpa_kernel

from audit_kam_natural_data import digest
from benchmark_kam_shared_kv_partition import split_attention
from kam_math_kl_protocol import write_json

PROTOCOL = "kam-fused-fork-attention-v1"
DEVICES = {"rtx6000":"NVIDIA RTX PRO 6000 Blackwell Server Edition", "l4":"NVIDIA L4"}
SHAPES = ((4075,21),(4088,19),(8171,21),(8192,32))
SETTINGS = ((64,1024),(128,1024),(64,2048),(128,2048),(64,0),(128,0))


@tr.jit
def _fork_part(Q,K,V,PrefixK,PrefixV,Part,Stats,Out,
               qb:tl.constexpr,qh:tl.constexpr,qs:tl.constexpr,qd:tl.constexpr,
               kb:tl.constexpr,kh:tl.constexpr,ks:tl.constexpr,kd:tl.constexpr,
               vb:tl.constexpr,vh:tl.constexpr,vs:tl.constexpr,vd:tl.constexpr,
               pkh:tl.constexpr,pks:tl.constexpr,pkd:tl.constexpr,
               pvh:tl.constexpr,pvs:tl.constexpr,pvd:tl.constexpr,
               HEADS:tl.constexpr,GROUP:tl.constexpr,S:tl.constexpr,P:tl.constexpr,D:tl.constexpr,
               TILE_Q:tl.constexpr,TILE_K:tl.constexpr,SPLIT:tl.constexpr,PARTS:tl.constexpr,SM:tl.constexpr):
    b = tl.program_id(0)
    h = tl.program_id(1)
    tile_and_part = tl.program_id(2)
    tile,part = tile_and_part//PARTS,tile_and_part%PARTS
    hk = h//GROUP
    rq = tile*TILE_Q+tl.arange(0,TILE_Q)
    dim = tl.arange(0,D)
    q = tl.load(Q+b*qb+h*qh+rq[:,None]*qs+dim[None,:]*qd,rq[:,None]<S,other=0)
    accum = tl.zeros((TILE_Q,D),tl.float32)
    bound = tl.full((TILE_Q,),-float("inf"),tl.float32)
    normal = tl.zeros((TILE_Q,),tl.float32)
    base = part*SPLIT
    for index in range(tl.minimum(SPLIT//TILE_K,tl.cdiv(P+S-base,TILE_K))):
        pos = base+index*TILE_K+tl.arange(0,TILE_K)
        old = pos<P
        live = pos-P
        # Prefix addresses are shared across branches. Every live address depends on b.
        k_addr = tl.where(old[:,None],PrefixK+hk*pkh+pos[:,None]*pks+dim[None,:]*pkd,
                         K+b*kb+hk*kh+live[:,None]*ks+dim[None,:]*kd)
        v_addr = tl.where(old[:,None],PrefixV+hk*pvh+pos[:,None]*pvs+dim[None,:]*pvd,
                         V+b*vb+hk*vh+live[:,None]*vs+dim[None,:]*vd)
        k = tl.load(k_addr,pos[:,None]<P+S,other=0)
        v = tl.load(v_addr,pos[:,None]<P+S,other=0)
        score = tl.dot(q,tl.trans(k))*SM
        valid = (pos[None,:]<P+S)&(pos[None,:]<=P+rq[:,None])
        score = tl.where(valid,score,-float("inf"))
        current = tl.maximum(bound,tl.max(score,axis=1))
        safe = tl.where(current==-float("inf"),0.,current)
        decay = tl.exp2(bound-safe)
        weights = tl.exp2(score-safe[:,None])
        normal = normal*decay+tl.sum(weights,axis=1)
        accum = accum*decay[:,None]+tl.dot(weights.to(v.dtype),v)
        bound = current
    loc = (b*HEADS+h)*S+rq
    if PARTS==1:
        tl.store(Out+loc[:,None]*D+dim[None,:],accum/normal[:,None],rq[:,None]<S)
    else:
        offset = loc*PARTS+part
        tl.store(Part+offset[:,None]*D+dim[None,:],accum,rq[:,None]<S)
        tl.store(Stats+offset*2,bound,rq<S)
        tl.store(Stats+offset*2+1,normal,rq<S)


@tr.jit
def _merge_fork(Part, Stats, Out, D:tl.constexpr, PARTS:tl.constexpr, BLOCK:tl.constexpr):
    row = tl.program_id(0)
    part = tl.arange(0,BLOCK)
    dim = tl.arange(0,D)
    at = row*PARTS+part
    bounds = tl.load(Stats+2*at,part<PARTS,other=-float("inf"))
    normal = tl.load(Stats+2*at+1,part<PARTS,other=0.)
    data = tl.load(Part+at[:,None]*D+dim[None,:],part[:,None]<PARTS,other=0.)
    renorm = tl.exp2(bounds-tl.max(bounds,axis=0))
    answer = tl.sum(data*renorm[:,None],axis=0)/tl.sum(normal*renorm,axis=0)
    tl.store(Out+row*D+dim,answer)


def fused(q,k,v,pk,pv,scale=None,*, tile=64, split=1024):
    batch,heads,suffix,dim = q.shape
    prefix = pk.shape[-2]
    assert batch==2 and dim==128 and k.size(0)==v.size(0)==batch
    assert suffix==k.size(-2)==v.size(-2) and pk.size(0)==pv.size(0)==1
    assert prefix==pv.size(-2) and pk.size(1)==pv.size(1)==k.size(1)==v.size(1)
    assert heads%k.size(1)==0 and q.dtype==k.dtype==v.dtype==pk.dtype==pv.dtype==torch.bfloat16
    split = split or tr.cdiv(prefix+suffix,tile)*tile
    assert split%tile==0
    parts = tr.cdiv(prefix+suffix,split)
    out = torch.empty(q.shape,device=q.device,dtype=q.dtype)
    if parts==1:
        data = stats = out
    else:
        dims=(batch,heads,suffix,parts)
        data=torch.empty((*dims,dim),device=q.device,dtype=torch.float32)
        stats=torch.empty((*dims,2),device=q.device,dtype=torch.float32)
    scaled = (dim**-.5 if scale is None else scale)*log2(e)
    _fork_part[(batch,heads,tr.cdiv(suffix,16)*parts)](q,k,v,pk,pv,data,stats,out,*q.stride(),*k.stride(),*v.stride(),
        *pk.stride()[1:],*pv.stride()[1:],heads,heads//k.size(1),suffix,prefix,dim,16,tile,split,parts,scaled,
        num_warps=4,num_stages=2)
    if parts>1:
        _merge_fork[(batch*heads*suffix,)](data,stats,out,dim,parts,tr.next_power_of_2(parts),num_warps=4)
    return out


def reference(q,k,v,pk,pv):
    batch,_,suffix,_=q.shape
    prefix=pk.size(-2)
    keys=torch.cat((pk.expand(batch,-1,-1,-1),k),dim=-2).float()
    values=torch.cat((pv.expand(batch,-1,-1,-1),v),dim=-2).float()
    keep=torch.arange(prefix+suffix,device=q.device)[None,:]<=prefix+torch.arange(suffix,device=q.device)[:,None]
    with sdpa_kernel(SDPBackend.MATH):
        return F.scaled_dot_product_attention(q.float(),keys,values,attn_mask=keep,enable_gqa=True)


def payload(prefix,suffix):
    shapes=((2,32,suffix,128),(2,8,suffix,128),(2,8,suffix,128),(1,8,prefix,128),(1,8,prefix,128))
    return [torch.randn((n,t,h,d),device="cuda",dtype=torch.bfloat16).transpose(1,2) for n,h,t,d in shapes]


def bench(work,chip):
    dev=torch.cuda.get_device_name()
    assert dev==DEVICES[chip]
    torch.manual_seed(734021)
    stats={}
    for prefix,suffix in SHAPES:
        inputs=payload(prefix,suffix)
        expected=reference(*inputs)
        options={"two-flash":split_attention(*inputs,None)}
        for tile,split in SETTINGS:
            options[f"tile{tile}-split{split}"]=fused(*inputs,tile=tile,split=split)
        modified=[*inputs]
        modified[1]=inputs[1].clone()
        modified[2]=inputs[2].clone()
        modified[1][1].fill_(5)
        modified[2][1].fill_(-5)
        audit,methods={},{}
        for name,result in options.items():
            error=float((result.float()-expected).abs().max())
            if name=="two-flash":
                def method(args): return split_attention(*args,None)
            else:
                tile,split=map(int,name.replace("tile","").replace("split","").split("-"))
                def method(args,t=tile,s=split): return fused(*args,tile=t,split=s)
            other=method(modified)
            cross_exact=torch.equal(result[0],other[0])
            assert cross_exact and error<=.012,(name,prefix,suffix,error)
            audit[name]={"max_fp32_error":error,"cross_branch_exact":cross_exact}
            methods[name]=method
        ids=list(methods)
        wall={name:[] for name in ids}
        device={name:[] for name in ids}
        # All allocation and live address setup are included. Events and synchronized wall time are both reported.
        for rep in range(9):
            r=rep%len(ids)
            for name in ids[r:]+ids[:r]:
                func=methods[name]
                start,end=torch.cuda.Event(enable_timing=True),torch.cuda.Event(enable_timing=True)
                torch.cuda.synchronize()
                begin=perf_counter()
                start.record()
                for _ in range(40):
                    func(inputs)
                end.record()
                end.synchronize()
                wall[name].append((perf_counter()-begin)*1e6/40)
                device[name].append(start.elapsed_time(end)*1000/40)
        rows={name:{"event_us":device[name],"wall_us":wall[name],
                   "median_event_us":median(device[name]),"median_wall_us":median(wall[name])}
              for name in ids}
        stats[f"{prefix}+{suffix}"]={"audit":audit,"timing":rows}
    candidates=set(next(iter(stats.values()))["timing"])-{"two-flash"}
    speed={key:[1-results["timing"][key]["median_wall_us"]/results["timing"]["two-flash"]["median_wall_us"]
               for results in stats.values()] for key in sorted(candidates)}
    passed=[key for key,savings in speed.items() if min(savings)>=.10]
    write_json(work/f"fused-fork-{chip}.json",{"protocol":PROTOCOL,"gpu":dev,"source_sha256":digest(Path(__file__)),
        "torch":str(torch.__version__),"triton":tr.__version__,"measurements":stats,
        "wall_savings_all_shapes":speed,"passed_10_percent_all_shapes":passed})


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("work",type=Path)
    cli.add_argument("chip",choices=DEVICES)
    args=cli.parse_args()
    with torch.inference_mode():
        bench(args.work,args.chip)
