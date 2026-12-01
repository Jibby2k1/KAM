"""Exercise an opt-in selector, with exact native fallback, on generated CPU data."""

import argparse
from collections import Counter
import ctypes
from hashlib import sha256
import inspect
import json
from pathlib import Path
import platform
from statistics import median
from time import perf_counter
from types import MethodType

import numpy as np
import torch

from kam.memory import routers
import kam_native_support_study as study

native_topk = torch.topk
select = None
paths = Counter()


class SelectedValues(torch.autograd.Function):
    @staticmethod
    def forward(ctx, score, index):
        ctx.save_for_backward(index)
        ctx.input_shape = score.shape
        return score.gather(-1,index)

    @staticmethod
    def backward(ctx, cotangent):
        (index,) = ctx.saved_tensors
        value_gradient = cotangent.new_zeros(ctx.input_shape).scatter_(-1,index,cotangent)
        return value_gradient, None


def candidate_topk(scores, k, dim):
    if (type(scores) is not torch.Tensor or k != 4 or dim != -1 or scores.ndim != 2
            or scores.shape[-1] != 64 or scores.dtype != torch.float32 or scores.device.type != 'cpu'
            or scores.layout != torch.strided or scores.is_conj() or scores.is_neg()
            or not scores.is_contiguous()):
        paths['layout fallback'] += 1
        return native_topk(scores,k=k,dim=dim)
    index = torch.empty((len(scores),4),dtype=torch.long,device=scores.device)
    assert select is not None
    decision = select(scores.data_ptr(), index.data_ptr(), len(scores))
    if decision:
        paths['nonfinite fallback' if decision == 1 else 'tie fallback'] += 1
        return native_topk(scores,k=k,dim=dim)
    paths['specialized'] += 1
    values = SelectedValues.apply(scores,index) if scores.requires_grad else scores.gather(-1,index)
    return values,index


def same(a,b):
    if a.dtype == torch.float32:
        return torch.equal(a.view(torch.int32),b.view(torch.int32))
    return torch.equal(a,b)


def direct_pair(example):
    x, y = (example.detach().requires_grad_() for _ in range(2))
    val,idx = native_topk(x,k=4,dim=-1)
    other,oid = candidate_topk(y,k=4,dim=-1)
    assert torch.equal(idx,oid) and same(val,other)
    upstream = torch.randn(val.shape,generator=fixture_random,dtype=val.dtype)
    upstream.reshape(-1)[::3] = -0.
    standard_gradient, = torch.autograd.grad(val,x,upstream)
    candidate_gradient, = torch.autograd.grad(other,y,upstream)
    assert same(standard_gradient,candidate_gradient)


def route_function():
    text = inspect.getsource(routers._make_route)
    old = 'values, indices = torch.topk(scores, k=k, dim=-1)'
    assert text.count(old)==1
    scope = dict(vars(routers)) | {'candidate_topk':candidate_topk}
    exec(compile(text.replace(old, 'values, indices = candidate_topk(scores, k=k, dim=-1)'),
                 '<opt-in-small-selector>', 'exec'),scope)
    return scope['_make_route']


def configure(branch):
    route = route_function()
    def alternate(router, query, keys, support_ids=None):
        assert router.tie_breaking == 'legacy' and support_ids is None
        scores = routers.pairwise_scores(query,keys,router.metric)
        return route(scores,router.top_k,router.temperature,keys.shape[0],
                     check_index_range=router.validate_generated_indices)
    branch.router.forward = MethodType(alternate,branch.router)


def branch_pair():
    branches = [study.make_branches(120121)[0]['top_four'] for _ in range(2)]
    configure(branches[1])
    optimizers = [torch.optim.AdamW(b.parameters(),lr=.001,weight_decay=.01) for b in branches]
    for _ in range(40):
        shape = (study.BATCH,study.WIDTH,study.fixture.MODEL_DIM)
        initial = torch.randn(shape,generator=fixture_random)
        upstream = torch.randn(shape,generator=fixture_random)
        gradients = []
        outputs = []
        routes = []
        for branch,opt in zip(branches,optimizers,strict=True):
            x = initial.detach().clone().requires_grad_()
            opt.zero_grad(set_to_none=True)
            route = branch.route(x,return_diagnostics=False)
            output = branch.gate(branch.retrieve(x,route)).reshape(shape)
            output.backward(upstream)
            routes.append(route)
            outputs.append(output)
            gradients.append([x.grad,*[p.grad for p in branch.parameters()]])
            opt.step()
        assert torch.equal(routes[0].indices,routes[1].indices)
        assert same(routes[0].scores,routes[1].scores) and same(routes[0].weights,routes[1].weights)
        assert same(*outputs)
        assert all(same(a,b) for a,b in zip(*gradients,strict=True))
        assert all(same(a,b) for a,b in zip(*(branch.parameters() for branch in branches),strict=True))


def paired_timing(n, *, trials=7, repeat=150):
    x = torch.randn((n,64),generator=fixture_random,requires_grad=True)
    delta = torch.randn((n,4),generator=fixture_random)
    functions = {'native':native_topk, 'guarded':candidate_topk}
    def clock(fn, backward):
        begin = perf_counter()
        for _ in range(repeat):
            value,_ = fn(x,k=4,dim=-1)
            if backward:
                torch.autograd.grad(value,x,delta)
        return (perf_counter()-begin)*1e6/repeat
    cases = {}
    for backward in (False,True):
        samples = {name:[] for name in functions}
        for t in range(trials):
            order = tuple(functions) if t%2==0 else tuple(reversed(functions))
            for name in order:
                samples[name].append(clock(functions[name],backward))
        cases['forward_backward' if backward else 'forward'] = {
            'samples_us':samples,'median_us':{k:median(v) for k,v in samples.items()}}
    return cases



def integrated(seed, trials=5):
    generated = np.random.default_rng(seed).integers(0,256,size=(96,study.WIDTH+1),dtype=np.uint8)
    raw = torch.from_numpy(generated.astype(np.int64))
    base = study.make_backbone(seed).eval().requires_grad_(False)
    hidden = study.contextual_states(base,raw[:,:-1])
    target = raw[:,1:]
    schedule = torch.from_numpy(study.schedule('branch',seed,len(hidden),76))
    variants = ('native','guarded')
    wall = {name:[] for name in variants}
    final_states = {}

    def run(name):
        branch = study.make_branches(seed)[0]['top_four']
        if name=='guarded':
            configure(branch)
        optimizer = torch.optim.AdamW(branch.parameters(),lr=.001,weight_decay=.01)
        elapsed = 0.
        for step, ids in enumerate(schedule):
            start = perf_counter()
            x = hidden[ids]
            optimizer.zero_grad(set_to_none=True)
            logits = base.lm_head(base.final_norm(x+branch(x)))
            loss = study.nll(logits,target[ids])
            assert torch.isfinite(loss)
            loss.backward()
            assert torch.isfinite(torch.nn.utils.clip_grad_norm_(branch.parameters(),1.))
            optimizer.step()
            if step >= 12:
                elapsed += perf_counter()-start
        route = branch.route(hidden[:8],return_diagnostics=False)
        return elapsed*1e6/64, (route.indices,route.scores,route.weights,
                                base.lm_head(base.final_norm(hidden[:8]+branch(hidden[:8]))),
                                *tuple(branch.state_dict().values()))

    dispatch_start = paths.copy()
    for trial in range(trials):
        for name in variants if trial%2==0 else tuple(reversed(variants)):
            duration,state = run(name)
            if name in final_states:
                assert all(same(a,b) for a,b in zip(state,final_states[name],strict=True))
            final_states[name] = state
            wall[name].append(duration)
        assert all(same(a,b) for a,b in zip(*(final_states[name] for name in variants),strict=True))
    return {'samples_us':wall,'median_us':{name:median(v) for name,v in wall.items()},
            'dispatch':dict(paths-dispatch_start),'matched_final_routes_outputs_and_state':True}



def run(library, output):
    global select, fixture_random
    binary = ctypes.CDLL(str(library.resolve()))
    select = binary.select_four_of_sixty_four
    select.argtypes = (ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int64)
    select.restype = ctypes.c_int
    study.configure(2)
    fixture_random = torch.Generator().manual_seed(120125)
    rows = [torch.randn((n,64),generator=fixture_random) for n in (0,1,32,1024,2048)]
    strict = torch.arange(64,dtype=torch.float32).view(1,-1)
    inside = strict.clone()
    inside[0, -1] = inside[0, -2]
    boundary = strict.clone()
    boundary[0, -4] = boundary[0, -5]
    nonfinite = []
    for value in (torch.nan, torch.inf, -torch.inf):
        exceptional = strict.clone()
        exceptional[0, 1] = value
        nonfinite.append(exceptional)
    signed_zero = -torch.arange(64,dtype=torch.float32).view(1,-1)
    signed_zero[0, 1] = 0.
    negative_extremes = strict.clamp_min(9).repeat(3,1)
    negative_extremes[0, 0] = -torch.finfo(torch.float32).max
    strided = torch.randn((16,128),generator=fixture_random)[:,::2]
    storage_offset = torch.randn((5,64),generator=fixture_random)[1:4]
    lazy_negative = torch._neg_view(strict)
    assert lazy_negative.is_contiguous() and lazy_negative.is_neg() and storage_offset.storage_offset() > 0
    rows += [inside,boundary,*nonfinite,signed_zero,negative_extremes,strided,storage_offset,
             lazy_negative,strict.double(),strict[:,:31]]
    for row in rows:
        direct_pair(row)
    branch_pair()
    fixtures = dict(paths)
    assert all(fixtures.get(case,0)>0 for case in ('specialized','layout fallback','nonfinite fallback','tie fallback'))
    results = {str(n):paired_timing(n,repeat=60 if n>=1024 else 150) for n in (1,32,1024,2048)}
    report = {'direct_score_gradient_cases':len(rows),'matched_branch_updates':40,
              'exact_bits_including_signed_zero':True,'fixture_dispatch':fixtures,'time_two_thread_torch':results,
              'generated_frozen_decoder_fit':{str(seed):integrated(seed) for seed in (120121,120127,120143)}}
    report.update({
        'protocol': 'kam-exact-small-top-four-cpu-screen-v1',
        'scope': 'Generated scores and generated-byte matched training only. The selector is opt-in.',
        'cpu_threads': torch.get_num_threads(), 'platform': platform.platform(), 'torch': str(torch.__version__),
        'source_sha256': {path.name:sha256(path.read_bytes()).hexdigest() for path in (
            Path(__file__), Path(__file__).with_name('kam_guarded_top_four.cpp'),
            Path(inspect.getfile(routers)).resolve(), Path(inspect.getfile(study)).resolve())},
        'library_sha256': sha256(library.read_bytes()).hexdigest(),
    })
    output.write_text(json.dumps(report,sort_keys=True,indent=2,allow_nan=False)+'\n')
    for n, cells in results.items():
        print(n, {name:result['median_us'] for name,result in cells.items()})

    print('integrated', {name:cell['median_us'] for name,cell in report['generated_frozen_decoder_fit'].items()})


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--library', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    run(args.library, args.output)
