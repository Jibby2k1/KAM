#!/usr/bin/env python3
"""Audit exact protected cached reads before timing them against a dense KV cache."""
import argparse
from pathlib import Path

import torch
from torch.nn.attention import SDPBackend, sdpa_kernel

from benchmark_kam_sparse_live_read import profile
from eval_kam_evidence_loss_extensions import RUNS,load_checkpoint
from eval_kam_pretrained import next_logits
from kam_adapter_preservation import SEEDS,digest
import kam_backbone_block_attention as prefill_source
from kam_backbone_block_attention import QUERY_TILE,block_attention
from kam_cached_protected_decode import FlashCache,ProtectedCache
from kam_live_token_factorial import GPU
from kam_math_kl_protocol import write_json
from kam_query_window_flash import WindowAttention
from prepare_kam_evidence_loss import read

PROTOCOL="kam-cached-protected-decode-v1"
SHAPES=((1,4096),(4,4096),(1,8192),(4,8192))
LAYER=24
TRACE=64


class CaptureLayer(WindowAttention):
    def forward(self,module,q,k,v,mask,dropout=0.0,scaling=None,**kwargs):
        if module.layer_idx==LAYER:
            assert scaling==q.size(-1)**-.5
            self.states=q,k,v
        return super().forward(module,q,k,v,mask,dropout,scaling,**kwargs)


def random_states(batch,width,mode):
    gen=torch.Generator(device="cuda").manual_seed(731270)
    q,k,v=tuple(torch.randn(batch,h,width,128,device="cuda",dtype=torch.bfloat16,generator=gen) for h in (32,8,8))
    if mode=="tied":
        q.zero_()
    return q,k,v


def differences(left,right):
    changed=int((left!=right).sum())
    return {"tested":left.numel(),"changed":changed,"max_abs_delta":float((left.float()-right.float()).abs().max())}


def check(states):
    q,k,v=states
    width=q.size(-2)
    reference,routes=block_attention(q,k,v,keep_first=True,record_routes=True)
    results=[]
    for start in (width-TRACE,width-TRACE+11):
        cache=ProtectedCache(q,k,v,start)
        outputs,chosen=[],[]
        for i in range(start,width):
            outputs.append(cache.step(q[:,:,i],k[:,:,i],v[:,:,i],i).clone())
            chosen.append(cache.routes[:,:,i//QUERY_TILE].clone())
        results.append({"start":start,
            "outputs":differences(torch.stack(outputs,dim=1),reference[:,start:]),
            "routes":differences(torch.stack(chosen,dim=-2),routes.index_select(-2,
                                 torch.arange(start,width,device=q.device)//QUERY_TILE))})
    return results


def timing(states):
    q,k,v=states
    start=q.size(-2)-TRACE
    protected=ProtectedCache(q,k,v,start)
    dense=FlashCache(k,v,start)
    parts=[(q[:,:,i],k[:,:,i],v[:,:,i],i) for i in range(start,q.size(-2))]

    def replay(cache):
        for args in parts:
            out=cache.step(*args)
        return out

    with sdpa_kernel(SDPBackend.FLASH_ATTENTION):
        assert torch.isfinite(replay(dense)).all()
        assert torch.isfinite(replay(protected)).all()
        intervals=profile({"protected":lambda:replay(protected),"flash":lambda:replay(dense),
                           "initialize_complete_means":protected.initialize_means},repeats=17)
    return {"trace_steps":len(parts),"proxy_route_output_extra_bytes":protected.extra_bytes,
            "cache_kv_bytes":sum(x.numel()*x.element_size() for x in (dense.keys,dense.values)),
            "timing":intervals}


@torch.inference_mode()
def run(root,source,work,index):
    assert torch.cuda.get_device_name()==GPU
    batch,width=SHAPES[index]
    inputs=work/f"transfer-{width}.json"
    fixture=work/"transfer-manifest.json"
    assert read(fixture)["fixture"][str(width)]["sha256"]==digest(inputs)
    ix=RUNS.index((SEEDS[0],"evidence"))
    _,info,model,stack,projection,_=load_checkpoint(root,source,work,ix)
    sample=torch.tensor([r["ids"] for r in read(inputs)["retrieval"][:batch]],device="cuda")
    assert sample.shape==(batch,width)
    observer=CaptureLayer(model)
    observer.mode="protected"
    with observer.installed():
        next_logits(model,stack,sample,torch.ones_like(sample,dtype=torch.bool),projection=projection)
    live=observer.states
    trials={name:check(random_states(batch,width,name)) for name in ("random","tied")}
    trials["model_layer"]=check(live)
    passed=all(not check[name]["changed"] for rows in trials.values() for check in rows for name in ("outputs","routes"))
    result={"parity":trials,"passed":passed}
    if passed:
        result |= timing(live)
    write_json(work/f"cached-decode-{batch}x{width}.json",info | {"protocol":PROTOCOL,
        "shape":[batch,width],"layer":LAYER,"fixture_sha256":digest(fixture),
        "prefill_source_sha256":digest(Path(prefill_source.__file__)),
        "cached_source_sha256":digest(Path(ProtectedCache.step.__code__.co_filename)), "results":result})


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for key in ("root","source","work"):
        p.add_argument(key,type=Path)
    p.add_argument("index",type=int,choices=range(len(SHAPES)))
    a=p.parse_args()
    run(a.root,a.source,a.work,a.index)
