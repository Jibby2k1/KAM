#!/usr/bin/env python3
"""Time complete teacher-forced Llama decoding with the protected cache prototype."""
import argparse
from contextlib import contextmanager
from functools import partial
from pathlib import Path

import torch
from torch.nn import functional as F
import triton

from benchmark_kam_sparse_live_read import profile
from eval_kam_evidence_loss_extensions import RUNS,load_checkpoint
from kam_adapter_preservation import SEEDS,digest
from kam_backbone_block_attention import BUDGET,GROUP,QUERY_TILE,block_attention
from kam_cached_protected_decode import FlashCache,ProtectedCache
from kam_exact_sparse_readout import exact_sparse_read
from kam_live_token_factorial import GPU
from kam_math_kl_protocol import write_json
from kam_pretrained_adapters import HEADS,WIDTH,mixed_precision
from kam_query_window_flash import WindowAttention
from prepare_kam_evidence_loss import read

PROTOCOL="kam-full-cached-protected-decode-v1"
SHAPES=((1,4096),(4,4096),(1,8192),(4,8192))
POLICIES=("flash","protected")
STEPS=64
CONFIDENCE=.25


def copy_prefix(tensor,capacity):
    shape=(*tensor.shape[:-2],capacity,tensor.size(-1))
    space=tensor.new_empty(shape)
    space[...,:tensor.size(-2),:].copy_(tensor)
    return space


class ExtendedFlash(FlashCache):
    def __init__(self,k,v,capacity):
        self.keys=copy_prefix(k,capacity)
        self.values=copy_prefix(v,capacity)

    @property
    def extra_bytes(self):
        return 0


class ExtendedProtected(ProtectedCache):
    def __init__(self,q,k,v,capacity):
        batch,heads,initial,dim=q.shape
        self.initial=initial
        self.keys=copy_prefix(k,capacity)
        self.values=copy_prefix(v,capacity)
        self.means=k.new_zeros((batch,k.size(1),triton.cdiv(capacity,GROUP),dim))
        self.routes=torch.empty((batch,heads,triton.cdiv(capacity,QUERY_TILE),BUDGET),
                                device=q.device,dtype=torch.int32)
        self.output=q.new_empty((batch,heads,dim))
        self.initialize_means()
        if initial%QUERY_TILE:
            tile_start=initial//QUERY_TILE*QUERY_TILE
            self.refresh(q[:,:,tile_start],tile_start)


class CachedBackbone(WindowAttention):
    def __init__(self,model,capacity):
        super().__init__(model)
        self.capacity=capacity
        self.position=None
        self.cache={}

    def forward(self,module,q,k,v,mask,dropout=0.0,scaling=None,**kwargs):
        layer=module.layer_idx
        assert mask is None and not dropout and q.size(-2)==k.size(-2) and module.is_causal
        assert scaling==q.size(-1)**-.5
        if self.position is None:
            assert layer not in self.cache
            self.cache[layer]=ExtendedProtected(q,k,v,self.capacity) if self.mode=="protected" else (
                ExtendedFlash(k,v,self.capacity))
            return super().forward(module,q,k,v,mask,dropout,scaling,**kwargs)
        assert q.size(-2)==1
        out=self.cache[layer].step(q[:,:,0],k[:,:,0],v[:,:,0],self.position)
        return out[:,None],None


class CachedAdapters:
    def __init__(self,stack,capacity):
        self.stack=stack
        self.capacity=capacity
        self.position=None
        self.cache={}

    def forward(self,adapter,x):
        z=adapter.down(F.rms_norm(x,(x.shape[-1],)))
        q,k,v=adapter.qkv(z).chunk(3,dim=-1)
        q=q+adapter.query_out(adapter.query_in(z))
        q,k,v=(r.unflatten(-1,(HEADS,WIDTH//HEADS)).transpose(1,2) for r in (q,k,v))
        if self.position is None:
            assert adapter not in self.cache
            self.cache[adapter]=(copy_prefix(k,self.capacity),copy_prefix(v,self.capacity))
        else:
            assert q.size(-2)==1
            keys,values=self.cache[adapter]
            keys[:,:,self.position].copy_(k[:,:,0])
            values[:,:,self.position].copy_(v[:,:,0])
            k,v=keys[:,:,:self.position+1],values[:,:,:self.position+1]
        mixed=exact_sparse_read(q,k,v,causal=True)
        return x+adapter.up(adapter.out(mixed.transpose(1,2).reshape_as(z))).to(x.dtype)

    @contextmanager
    def installed(self):
        methods=[(adapter,adapter.forward) for adapter in self.stack.modules]
        for adapter,_ in methods:
            adapter.forward=partial(self.forward,adapter)
        try:
            yield
        finally:
            for adapter,forward in methods:
                adapter.forward=forward


class Session:
    def __init__(self,model,stack,width):
        self.model=model
        self.backbone=CachedBackbone(model,width)
        self.adapters=CachedAdapters(stack,width)
        self.positions=torch.arange(width,device="cuda").unsqueeze(0)

    def bind(self,mode,caches,position):
        self.backbone.mode=mode
        self.backbone.cache,self.adapters.cache=caches
        self.backbone.position=self.adapters.position=position

    @contextmanager
    def installed(self):
        with self.backbone.installed(), self.adapters.installed():
            yield

    def project(self,ids,positions):
        hidden=self.model.model(input_ids=ids,position_ids=positions,use_cache=False).last_hidden_state
        return self.model.lm_head(hidden[:,-1:])[:,0].float()

    def prefill(self,mode,tokens,start):
        self.bind(mode,({},{}),None)
        logits=self.project(tokens[:,:start],self.positions[:,:start])
        return logits,(self.backbone.cache,self.adapters.cache)

    def decode(self,mode,tokens,caches,start,stop,audit=False):
        captured=[]
        for i in range(start,stop):
            self.bind(mode,caches,i)
            logits=self.project(tokens[:,i:i+1],self.positions[:,i:i+1])
            if audit:
                captured.append(logits)
        if audit:
            return torch.stack(captured,dim=1)
        return logits

    def clear(self):
        self.bind("flash",({},{}),None)


def diff(expected,observed):
    assert torch.isfinite(observed).all() and torch.isfinite(expected).all()
    assert expected.shape==observed.shape
    top=expected.topk(2,dim=-1)
    expected_token=expected.argmax(-1)
    agree=observed.argmax(-1)==expected_token
    confident=top.values[...,0]-top.values[...,1]>=CONFIDENCE
    error=(expected-observed).abs()
    return {"token_checks":agree.numel(),"matched_tokens":int(agree.sum()),"confident_tokens":int(confident.sum()),
            "confident_disagreements":int((~agree & confident).sum()),"max_abs_logit_delta":float(error.max()),
            "mean_abs_logit_delta":float(error.mean())}


def memory(caches):
    backbone,adapters=caches
    assert len(backbone)==32 and len(adapters)==4
    def bytes_of(t):
        return t.numel()*t.element_size()
    return {"backbone_kv":sum(bytes_of(c.keys)+bytes_of(c.values) for c in backbone.values()),
            "route_metadata":sum(c.extra_bytes for c in backbone.values()),
            "adapter_kv":sum(bytes_of(k)+bytes_of(v) for k,v in adapters.values())}


def check(model,stack,ordinary,cached,mode,tokens,width):
    ordinary.mode=mode
    with ordinary.installed():
        stack.context(None,False)
        hidden=model.model(input_ids=tokens,position_ids=cached.positions,use_cache=False).last_hidden_state
    checked=[]
    for start in (width-STEPS,width-STEPS+11):
        expected=torch.stack([model.lm_head(hidden[:,i:i+1])[:,0].float()
                              for i in range(start-1,width)],dim=1)
        with cached.installed():
            initial,state=cached.prefill(mode,tokens,start)
            trace=cached.decode(mode,tokens,state,start,width,audit=True)
        record=diff(expected,torch.cat((initial[:,None],trace),dim=1))
        checked.append({"initial":start,"scope":memory(state)} | record)
        cached.clear()
    return checked


def duration(cached,tokens,width):
    start=width-STEPS
    prepared={}
    with cached.installed():
        for mode in POLICIES:
            _,prepared[mode]=cached.prefill(mode,tokens,start)

        def prefix(mode):
            out,_=cached.prefill(mode,tokens,start)
            cached.clear()
            return out

        def decode(mode):
            out=cached.decode(mode,tokens,prepared[mode],start,width)
            cached.clear()
            return out

        def request(mode):
            _,state=cached.prefill(mode,tokens,start)
            out=cached.decode(mode,tokens,state,start,width)
            cached.clear()
            return out

        actions={f"{mode}/{name}":partial(action,mode) for mode in POLICIES
                 for name,action in (("prefill",prefix),("decode",decode),("request",request))}
        measured=profile(actions,repeats=9)
    return {"timing":measured,"resident_cache":{key:memory(value) for key,value in prepared.items()}}


@torch.inference_mode()
def run(root,source,work,index):
    assert torch.cuda.get_device_name()==GPU
    batch,width=SHAPES[index]
    path,manifest=work/f"transfer-{width}.json",work/"transfer-manifest.json"
    assert read(manifest)["fixture"][str(width)]["sha256"]==digest(path)
    raw=read(path)
    ix=RUNS.index((SEEDS[0],"evidence"))
    _,info,model,stack,_,_=load_checkpoint(root,source,work,ix)
    ordinary=WindowAttention(model)
    cached=Session(model,stack,width)
    eval_ids=[r["ids"] for r in raw["retrieval"][:8]]
    assert len(eval_ids)==8
    batches=[torch.tensor(eval_ids[i:i+batch],device="cuda") for i in range(0,8,batch)]
    with mixed_precision():
        checks={mode:[check(model,stack,ordinary,cached,mode,t,width) for t in batches] for mode in POLICIES}
        decisions={}
        for mode,table in checks.items():
            cases=[r for group in table for r in group]
            agreement=sum(r["matched_tokens"] for r in cases)/sum(r["token_checks"] for r in cases)
            decisions[mode]={"agreement":agreement,
                "passed":agreement>=.99 and not any(r["confident_disagreements"] for r in cases)}
        body={"checks":checks,"decisions":decisions}
        if all(row["passed"] for row in decisions.values()):
            tokens=torch.tensor([p["windows"][0][:-1] for p in raw["pg19"][:batch]],device="cuda")
            body |= duration(cached,tokens,width)
    write_json(work/f"full-cached-decode-{batch}x{width}.json",info | {"protocol":PROTOCOL,"shape":[batch,width],
        "steps":STEPS,"fixture_sha256":digest(manifest),"confidence_threshold":CONFIDENCE,
        "benchmark_source_sha256":digest(Path(__file__)),
        "cache_source_sha256":digest(Path(ProtectedCache.step.__code__.co_filename)),"results":body})


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for key in ("root","source","work"):
        p.add_argument(key,type=Path)
    p.add_argument("index",type=int,choices=range(len(SHAPES)))
    a=p.parse_args()
    run(a.root,a.source,a.work,a.index)
