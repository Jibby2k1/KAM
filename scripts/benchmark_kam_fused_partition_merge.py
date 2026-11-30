#!/usr/bin/env python3
"""Keep both Flash partition reads and remove eager elementwise merge launches."""

import argparse
from pathlib import Path
from statistics import median
from time import perf_counter

import torch
import triton as tr
import triton.language as tl

from audit_kam_natural_data import digest
from benchmark_kam_fused_fork_attention import DEVICES, SHAPES, payload
from benchmark_kam_shared_kv_partition import split_attention
from kam_math_kl_protocol import write_json

PROTOCOL = "kam-shared-kv-fused-partition-merge-v1"
ARMS = ("two-flash-eager", "two-flash-fused-sigmoid", "two-flash-native-sigmoid")


@tr.jit
def _merge(Old,Live,OldLSE,LiveLSE,Weight,Out,
           oh:tl.constexpr,os:tl.constexpr,od:tl.constexpr,
           lb:tl.constexpr,lh:tl.constexpr,ls:tl.constexpr,ld:tl.constexpr,
           coh:tl.constexpr,cos:tl.constexpr,clb:tl.constexpr,clh:tl.constexpr,cls:tl.constexpr,
           wb:tl.constexpr,wh:tl.constexpr,ws:tl.constexpr,
           H:tl.constexpr,N:tl.constexpr,D:tl.constexpr,
           EXTERNAL:tl.constexpr,TILE:tl.constexpr):
    linear=tl.program_id(0)*TILE+tl.arange(0,TILE)
    feature=linear%D
    word=linear//D
    row=word%N
    head=(word//N)%H
    branch=word//(H*N)
    oldrow=branch*N+row
    mask=branch<2
    a=tl.load(Live+branch*lb+head*lh+row*ls+feature*ld,mask,other=0).to(tl.float32)
    b=tl.load(Old+head*oh+oldrow*os+feature*od,mask,other=0).to(tl.float32)
    if EXTERNAL:
        q=tl.load(Weight+branch*wb+head*wh+row*ws,mask,other=0).to(tl.float32)
    else:
        x=tl.load(OldLSE+head*coh+oldrow*cos,mask,other=0)
        y=tl.load(LiveLSE+branch*clb+head*clh+row*cls,mask,other=0)
        q=1./(1.+tl.exp(y-x))
    tl.store(Out+linear,a+q*(b-a),mask)


def merge(old, live, old_lse, live_lse, mode):
    b,h,n,d=live.shape
    assert b==2 and old.shape==(1,h,2*n,d)
    external=mode==ARMS[2]
    if external:
        log_old=old_lse[...,:b*n].float().reshape(h,b,n).transpose(0,1)
        weight=torch.sigmoid(log_old-live_lse[...,:n].float())
        assert weight.shape==(b,h,n)
        strides=weight.stride()
    else:
        weight=live_lse
        strides=(0,0,0)
    result=torch.empty_like(live,memory_format=torch.contiguous_format)
    tile=256
    _merge[(tr.cdiv(result.numel(),tile),)](old,live,old_lse,live_lse,weight,result,
        *old.stride()[1:],*live.stride(),*old_lse.stride()[1:],*live_lse.stride(),*strides,
        h,n,d,external,tile,num_warps=4,enable_fp_fusion=False)
    return result


def attention(q,k,v,pk,pv,scale,mode):
    if mode==ARMS[0]:
        return split_attention(q,k,v,pk,pv,scale)
    b,h,n,d=q.shape
    combined=q.transpose(0,1).reshape(1,h,b*n,d).contiguous()
    flash=torch.ops.aten._scaled_dot_product_flash_attention.default
    old,old_lse,*_=flash(combined,pk,pv,0.,False,False,scale=scale)
    live,live_lse,*_=flash(q,k,v,0.,True,False,scale=scale)
    return merge(old,live,old_lse,live_lse,mode)


def run(work,chip):
    dev=torch.cuda.get_device_name()
    assert dev==DEVICES[chip]
    torch.manual_seed(734119)
    report={}
    for prefix,suffix in SHAPES:
        a=payload(prefix,suffix)
        audit={}
        for arm in ARMS[1:]:
            matches,errors,sums=0,[],0
            for scale in (.5,1.,3.):
                items=[a[0]*scale,a[1]*scale,*a[2:]]
                expected=attention(*items,None,ARMS[0])
                obtained=attention(*items,None,arm)
                torch.testing.assert_close(obtained,expected,atol=.002,rtol=.008)
                matches+=int((expected==obtained).sum())
                sums+=expected.numel()
                errors.append(float((expected-obtained).abs().max()))
                other=items[1].clone()
                other[1].fill_(4)
                changed=attention(items[0],other,*items[2:],None,arm)
                assert torch.equal(obtained[0],changed[0])
            if arm==ARMS[2]:
                assert matches==sums,(arm,prefix,suffix,matches,sums)
            audit[arm]={"bitwise":matches,"total":sums,"max_abs_deviation":max(errors),
                        "cross_branch_exact":True}
        wall={arm:[] for arm in ARMS}
        device={arm:[] for arm in ARMS}
        for at in range(12):
            rotate=at%len(ARMS)
            for arm in ARMS[rotate:]+ARMS[:rotate]:
                torch.cuda.synchronize()
                start,stop=torch.cuda.Event(enable_timing=True),torch.cuda.Event(enable_timing=True)
                began=perf_counter()
                start.record()
                for _ in range(60):
                    attention(*a,None,arm)
                stop.record()
                stop.synchronize()
                device[arm].append(start.elapsed_time(stop)*1000/60)
                wall[arm].append((perf_counter()-began)*1e6/60)
        report[f"{prefix}+{suffix}"]={"audit":audit,"wall_us":wall,"event_us":device,
                                      "wall_medians_us":{k:median(v) for k,v in wall.items()}}
    gains={candidate:[1-r["wall_medians_us"][candidate]/r["wall_medians_us"][ARMS[0]]
                      for r in report.values()] for candidate in ARMS[1:]}
    winners=[name for name,by_shape in gains.items() if min(by_shape)>=.10]
    write_json(work/f"partition-merge-{chip}.json",{"protocol":PROTOCOL,"gpu":dev,"source_sha256":digest(Path(__file__)),
        "torch":str(torch.__version__),"triton":tr.__version__,"shapes":report,
        "wall_savings_by_shape":gains,"ten_percent_all_shapes":winners})


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("work",type=Path)
    p.add_argument("chip",choices=DEVICES)
    a=p.parse_args()
    with torch.inference_mode():
        run(a.work,a.chip)
