#!/usr/bin/env python3
"""Reuse the frozen oracle fit and timing code with the current materialized-score guard."""

from hashlib import sha256
import inspect
import ctypes
from statistics import median
from time import perf_counter, process_time
from types import MethodType, SimpleNamespace

import numpy as np
import torch

import profile_kam_small_top_four as probe

study = probe.study
routers = probe.routers
guarded = probe.candidate_topk
Values = probe.SelectedValues
dispatch = probe.paths


def load_selector(path):
    binary = ctypes.CDLL(str(path.resolve()))
    probe.select = binary.select_four_of_sixty_four
    probe.select.argtypes = (ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int64)
    probe.select.restype = ctypes.c_int


PROTOCOL = 'kam-generated-three-arm-top-four-oracle-x86-v1'
SEEDS = (170941, 170947, 170953, 170957)
SMOKE_SEED = 170933
THREADS = (1, 2)
ARMS = ('native', 'guarded', 'known_indices')
WARMUP = 12
TIMED = 64
REPETITIONS = 12
TOTAL = WARMUP + TIMED


def generated(seed):
    return np.random.default_rng(seed).integers(0,256,size=(96,study.WIDTH+1),dtype=np.uint8)


def payload(seed, expected_hash, steps=TOTAL):
    source=generated(seed)
    assert sha256(source.tobytes()).hexdigest()==expected_hash
    raw=torch.from_numpy(source.astype(np.int64))
    frozen=study.make_backbone(seed).eval().requires_grad_(False)
    features=study.contextual_states(frozen,raw[:,:-1])
    schedule=torch.from_numpy(study.schedule('branch',seed,len(features),steps))
    return frozen,features,raw[:,1:],schedule


def alt_route(selector):
    text=inspect.getsource(routers._make_route)
    pattern='values, indices = torch.topk(scores, k=k, dim=-1)'
    assert text.count(pattern)==1
    scope=dict(vars(routers)) | {'selector':selector}
    exec(compile(text.replace(pattern,'values, indices = selector(scores, k=k, dim=-1)'),
                 '<three-arm-replay-route>','exec'),scope)
    return scope['_make_route']


def arm(seed, mode, audit):
    branch=study.make_branches(seed)[0]['top_four']
    optimizer=torch.optim.AdamW(branch.parameters(),lr=.001,weight_decay=.01)
    context=SimpleNamespace(indices=None,last=None)
    original=branch.router.forward
    if mode=='native':
        if audit:
            def record(self, query, keys, support_ids=None):
                result=original(query,keys,support_ids)
                context.last=result
                return result
            branch.router.forward=MethodType(record,branch.router)
        return branch,optimizer,context
    if mode=='guarded':
        choose=guarded
    else:
        def choose(scores,k,dim):
            idx=context.indices
            return Values.apply(scores,idx),idx
    route=alt_route(choose)
    def alternate(self,query,keys,support_ids=None):
        assert support_ids is None and self.tie_breaking=='legacy'
        scores=routers.pairwise_scores(query,keys,self.metric)
        result=route(scores,self.top_k,self.temperature,keys.shape[0],check_index_range=self.validate_generated_indices)
        if audit:
            context.last=result
        return result
    branch.router.forward=MethodType(alternate,branch.router)
    return branch,optimizer,context


def update(frozen, branch, optimizer, x, y):
    optimizer.zero_grad(set_to_none=True)
    logits=frozen.lm_head(frozen.final_norm(x+branch(x)))
    loss=study.nll(logits,y)
    assert torch.isfinite(loss)
    loss.backward()
    norm=torch.nn.utils.clip_grad_norm_(branch.parameters(),1.)
    assert torch.isfinite(norm)
    optimizer.step()
    return logits, loss


def same(a,b):
    if isinstance(a,torch.Tensor):
        assert isinstance(b,torch.Tensor) and a.shape==b.shape and a.dtype==b.dtype
        if a.dtype==torch.float32:
            return torch.equal(a.detach().contiguous().view(torch.int32),b.detach().contiguous().view(torch.int32))
        if a.dtype==torch.float64:
            return torch.equal(a.detach().contiguous().view(torch.int64),b.detach().contiguous().view(torch.int64))
        return torch.equal(a,b)
    if isinstance(a,dict):
        return a.keys()==b.keys() and all(same(v,b[k]) for k,v in a.items())
    if isinstance(a,(list,tuple)):
        return len(a)==len(b) and all(same(v,w) for v,w in zip(a,b,strict=True))
    return a==b


def record(model,optimizer):
    return model.state_dict(),optimizer.state_dict()


def audit(seed, data):
    frozen,features,labels,schedule=data
    running={k:arm(seed,k,True) for k in ARMS}
    cached=[]
    p0=dispatch.copy()
    for tick,ids in enumerate(schedule):
        outputs={}
        for mode,(branch,opt,ctx) in running.items():
            if mode=='known_indices':
                ctx.indices=cached[tick]
            out=update(frozen,branch,opt,features[ids],labels[ids])
            routes=(ctx.last.indices,ctx.last.scores,ctx.last.weights)
            outputs[mode]=routes,out,list(p.grad for p in branch.parameters()),record(branch,opt)
            if mode=='native':
                cached.append(ctx.last.indices.detach().clone())
        for mode in ARMS[1:]:
            keys=('routes','logits_and_loss','first_order_gradients','model_and_optimizer')
            for key,a,b in zip(keys,outputs['native'],outputs[mode],strict=True):
                assert same(a,b),(seed,tick,mode,key)
    return cached,outputs['native'][-1],dict(dispatch-p0)


def measure(seed, mode, data, cached, final):
    frozen,features,labels,schedule=data
    branch,opt,context=arm(seed,mode,False)
    p0=dispatch.copy()
    for tick,ids in enumerate(schedule[:WARMUP]):
        if mode=='known_indices':
            context.indices=cached[tick]
        update(frozen,branch,opt,features[ids],labels[ids])
    start_cpu=process_time()
    start=perf_counter()
    for tick,ids in enumerate(schedule[WARMUP:],start=WARMUP):
        if mode=='known_indices':
            context.indices=cached[tick]
        update(frozen,branch,opt,features[ids],labels[ids])
    wall=(perf_counter()-start)*1e6/TIMED
    cpu=(process_time()-start_cpu)*1e6/TIMED
    assert same(final,record(branch,opt)),(seed,mode,'timed fit final parity')
    return wall,cpu,dict(dispatch-p0)


def saving(reference,candidate):
    deltas=[a-b for a,b in zip(reference,candidate,strict=True)]
    m=median(deltas)
    mad=median(abs(a-m) for a in deltas)
    return {'by_paired_block_us':deltas,'median_us':m,'paired_saving_MAD_us':mad,
            'positive_blocks':sum(a>0 for a in deltas),'clears_operational_jitter':m>2*mad and sum(a>0 for a in deltas)>=9,
            'fraction_of_native_wall_median':m/median(reference)}

