#!/usr/bin/env python3
"""Test a two-worker guard using the frozen generated-only top-four workload."""

import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import ctypes
from hashlib import sha256
import json
import os
from pathlib import Path
import platform
import sys
from types import FunctionType, MethodType, SimpleNamespace

ROOT = Path(__file__).resolve().parent
REFERENCE = Path(os.environ.get('KAM_TOP_FOUR_REFERENCE', '/private/tmp/kam-dec01/top_four_oracle_x86_cpu/stage'))
sys.path[:0] = [str(REFERENCE/'source'), str(REFERENCE/'source/scripts'), str(REFERENCE)]
import fit_engine as engine
import numpy as np
import torch

SMOKE_SEED = 186811
SEEDS = (186817, 186827, 186833, 186853)
ARMS = ('native', 'serial', 'parallel', 'known_indices')
WILLIAMS = (
    ('native', 'serial', 'parallel', 'known_indices'),
    ('serial', 'known_indices', 'native', 'parallel'),
    ('parallel', 'native', 'known_indices', 'serial'),
    ('known_indices', 'parallel', 'serial', 'native'),
)
WARMUP, TIMED, TRIALS, PARALLEL_AT = 12, 64, 12, 256


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def source_pins():
    paths = ('fit_engine.py', 'source/scripts/profile_kam_small_top_four.py',
             'source/scripts/kam_guarded_top_four.cpp', 'source/kam/memory/routers.py')
    reference_lock = json.loads((REFERENCE/'manifest.json').read_bytes())
    files = REFERENCE/'sources.sha256'
    assert digest(files) == reference_lock['source_lock_sha256']
    registered = dict(line.split(maxsplit=1)[::-1] for line in files.read_text().splitlines())
    selected = {}
    for path in paths:
        expected = registered.get(path, registered.get('./' + path))
        actual = digest(REFERENCE/path)
        assert expected is not None and actual == expected, path
        selected[path] = actual
    return selected


def attach(library, name, parameters, result):
    function = getattr(library, name)
    function.argtypes, function.restype = parameters, result
    return function


class Selector:
    def __init__(self, path, helper_cpu):
        library = ctypes.CDLL(str(path.resolve()))
        ptr, integer, count = ctypes.c_void_p, ctypes.c_int, ctypes.c_int64
        self.serial = attach(library, 'select_four_of_sixty_four', (ptr, ptr, count), integer)
        self.make = attach(library, 'make_parallel_selector', (integer,), ptr)
        self.helper = attach(library, 'parallel_helper_initial_cpu', (ptr,), integer)
        self.completed = attach(library, 'parallel_helper_completed_calls', (ptr,), ctypes.c_uint64)
        self.run = attach(library, 'select_parallel_four', (ptr, ptr, ptr, count), integer)
        self.close = attach(library, 'close_parallel_selector', (ptr,), None)
        self.cpu = helper_cpu
        self.calls = Counter()

    def __enter__(self):
        self.handle = self.make(self.cpu)
        if self.handle is None:
            raise RuntimeError('persistent selector helper did not initialize on its assigned core')
        self.observed_helper_cpu = self.helper(self.handle)
        assert self.cpu < 0 or self.observed_helper_cpu == self.cpu
        return self

    def __exit__(self, *_):
        self.close(self.handle)
        self.handle = None

    def parallel(self, scores, indices, rows):
        self.calls['parallel_requested' if rows >= PARALLEL_AT else 'serial_for_small_input'] += 1
        return self.run(self.handle, scores, indices, rows)

    def helper_calls(self):
        return self.completed(self.handle)


def guard_with(selector):
    """Use the pinned Python guard and exact backward with private dispatch state."""
    source = engine.probe.candidate_topk
    paths = Counter()
    guard = FunctionType(source.__code__, dict(source.__globals__, select=selector, paths=paths), source.__name__)
    return guard, paths


def bits_equal(a, b):
    assert a.shape == b.shape and a.dtype == b.dtype
    bits = {torch.float32: torch.int32, torch.float64: torch.int64,
            torch.float16: torch.int16, torch.bfloat16: torch.int16}
    if a.dtype in bits:
        ada = a.detach().contiguous().view(bits[a.dtype])
        bda = b.detach().contiguous().view(bits[a.dtype])
        return torch.equal(ada, bda)
    return torch.equal(a, b)


def one_pair(source, candidates, k, dim, rng):
    inputs = [source.detach().requires_grad_() for _ in range(len(candidates) + 1)]
    bases = [torch.topk, *candidates]
    outputs = [fn(x, k=k, dim=dim) for x, fn in zip(inputs, bases, strict=True)]
    upstream = torch.randn(outputs[0][0].shape, generator=rng, dtype=source.dtype)
    upstream.flatten()[::3] = -0.
    grads = [torch.autograd.grad(values, x, upstream)[0] for x,(values, _) in zip(inputs, outputs, strict=True)]
    for ((value, ids), grad) in zip(outputs[1:], grads[1:], strict=True):
        assert bits_equal(value, outputs[0][0]) and torch.equal(ids, outputs[0][1])
        assert bits_equal(grad, grads[0])


def direct(serial, parallel, counters):
    rng = torch.Generator().manual_seed(SMOKE_SEED)
    strict = torch.arange(64, dtype=torch.float32).repeat(513, 1)
    shape_cases = (0, 1, 31, 255, 256, 257, 513, 1024, 2049)
    cases = [(f'finite_{n}', torch.randn(n, 64, generator=rng), 4, -1, 'specialized') for n in shape_cases]
    cases.extend([
        ('nonzero_storage_offset', strict[1:], 4, -1, 'specialized'),
        ('negative_view', torch._neg_view(strict), 4, -1, 'layout fallback'),
        ('strided_columns', torch.randn(513, 128, generator=rng)[:, ::2], 4, -1, 'layout fallback'),
        ('fp64', strict.double(), 4, -1, 'layout fallback'),
        ('bf16', strict.bfloat16(), 4, -1, 'layout fallback'),
        ('fp16', strict.half(), 4, -1, 'layout fallback'),
        ('rank3', strict.reshape(3, 171, 64), 4, -1, 'layout fallback'),
        ('positive_dim', strict, 4, 1, 'layout fallback'),
        ('k_five', strict, 5, -1, 'layout fallback'),
        ('different_width', strict[:, :41].contiguous(), 4, -1, 'layout fallback'),
    ])
    assert cases[10][1].is_neg() and strict[1:].storage_offset() > 0
    for r in (2, 256, 512):
        for source in (float('nan'), float('inf'), float('-inf')):
            p = strict.clone()
            p[r, 5] = source
            cases.append((f'nonfinite_{source}_{r}', p, 4, -1, 'nonfinite fallback'))
        inside = strict.clone(); inside[r, 63] = inside[r, 62]
        cutoff = strict.clone(); cutoff[r, 60] = cutoff[r, 59]
        zeros = -strict.clone(); zeros[r, 1] = 0.
        for name, example in (('internal', inside), ('cutoff', cutoff), ('signed_zero', zeros)):
            cases.append((f'{name}_tie_{r}', example, 4, -1, 'tie fallback'))
    for front, back in (('tie', 'nonfinite'), ('nonfinite', 'tie')):
        raw = strict.clone()
        down, up = {'tie': (60, 59.0), 'nonfinite': (5, float('inf'))}[front], {'tie': (60, 59.0), 'nonfinite': (5, float('inf'))}[back]
        raw[12, down[0]] = down[1]; raw[300, up[0]] = up[1]
        cases.append((f'first_failure_{front}_before_{back}', raw, 4, -1, f'{front} fallback'))
    safe_ties = strict.clone(); safe_ties[:, 2:30] = -torch.finfo(torch.float32).max
    cases.append(('ties_far_below_boundary', safe_ties, 4, -1, 'specialized'))
    # Positive subnormal float32 values and extreme finite scores are still strict.
    subnormal = torch.arange(1, 65, dtype=torch.int32).view(torch.float32).repeat(513, 1)
    cases.append(('subnormal_scores', subnormal, 4, -1, 'specialized'))
    for case, data, k, dim, expected in cases:
        prior = [counts.copy() for counts in counters]
        try:
            one_pair(data, (serial, parallel), k, dim, rng)
        except AssertionError as err:
            raise AssertionError(case) from err
        assert all(counts-old == {expected:1} for counts,old in zip(counters, prior, strict=True)), case
    return {'cases': [row[0] for row in cases], 'direct_case_count': len(cases),
            'strict_values_and_signed_zero_gradients': True,
            'whole_batch_first_failing_shard_reason_preserved': True}


def arm(seed, name, serial, parallel):
    if name in ('native', 'known_indices'):
        return engine.arm(seed, name, True)
    branch, opt, ctx = engine.arm(seed, 'native', False)
    choose = serial if name == 'serial' else parallel
    route = engine.alt_route(choose)

    def alternate(router, query, keys, support_ids=None):
        assert support_ids is None and router.tie_breaking == 'legacy'
        scores = engine.routers.pairwise_scores(query, keys, router.metric)
        ctx.last = route(scores, router.top_k, router.temperature, keys.shape[0],
                         check_index_range=router.validate_generated_indices)
        return ctx.last

    branch.router.forward = MethodType(alternate, branch.router)
    return branch, opt, ctx


def matched_training(seed, serial, parallel, steps):
    source = engine.generated(seed)
    source_sha = sha256(source.tobytes()).hexdigest()
    model, embedding, target, order = engine.payload(seed, source_sha, steps=steps)
    branches = {name: arm(seed, name, serial, parallel) for name in ARMS}
    observed = []
    for tick, ids in enumerate(order):
        reference_indices = None
        values = {}
        for name, (net,opt,context) in branches.items():
            if name == 'known_indices':
                assert reference_indices is not None
                context.indices = reference_indices
            x = embedding[ids].detach().requires_grad_()
            logits, loss = engine.update(model,net,opt,x,target[ids])
            route = context.last
            if name == 'native':
                reference_indices = route.indices.detach().clone()
            values[name] = ((route.indices,route.scores,route.weights),(logits,loss),
                            [x.grad,*[p.grad for p in net.parameters()]],engine.record(net,opt))
        for name in ARMS[1:]:
            assert engine.same(values['native'], values[name]), (seed, tick, name)
        observed.append(reference_indices)
    route_bytes = torch.stack(observed).contiguous().numpy().tobytes()
    return {'seed':seed,'updates':steps,'branches':list(ARMS),'generated_bytes_sha256':source_sha,
            'same_slot_routes_scores_weights_logits_losses_and_gradients_exact':True,
            'model_and_full_adam_state_exact_after_each_update':True,
            'native_same_slot_indices_sha256':sha256(route_bytes).hexdigest()}


def execution_fixtures(selector):
    def raw(scores, parallel):
        ids = torch.empty((scores.shape[0], 4), dtype=torch.int64)
        if parallel:
            code = selector.run(selector.handle, scores.data_ptr(), ids.data_ptr(), scores.shape[0])
        else:
            code = selector.serial(scores.data_ptr(), ids.data_ptr(), scores.shape[0])
        return code, ids if code == 0 else None

    source = torch.arange(1, 65, dtype=torch.int32).view(torch.float32).repeat(513, 1)
    flush_control = torch.set_flush_denormal(False)
    if flush_control:
        before = selector.helper_calls()
        try:
            for mode in (False, True, False):
                assert torch.set_flush_denormal(mode)
                reference, candidate = raw(source, False), raw(source, True)
                assert engine.same(reference, candidate), mode
        finally:
            torch.set_flush_denormal(False)
        assert selector.helper_calls() - before == 3

    rng = torch.Generator().manual_seed(SMOKE_SEED + 1)
    sources = [torch.randn(1025 + i, 64, generator=rng) for i in range(8)]
    serial_states = [raw(scores, False) for scores in sources]
    before = selector.helper_calls()
    with ThreadPoolExecutor(max_workers=2) as callers:
        futures = [callers.submit(raw, scores, True) for scores in sources]
        assert all(engine.same(old, future.result()) for old,future in zip(serial_states,futures,strict=True))
    assert selector.helper_calls() - before == len(sources)
    return {'floating_environment_switch_fixture': 'passed' if flush_control else 'unsupported on host',
            'concurrent_callers_match_sequential_native_guard': True, 'concurrent_requests':len(sources)}


def proposal():
    adjacency = Counter((a,b) for block in WILLIAMS for a,b in zip(block, block[1:]))
    assert len(adjacency) == 12 and set(adjacency.values()) == {1}
    assert set(SEEDS).isdisjoint(engine.SEEDS + (engine.SMOKE_SEED, SMOKE_SEED))
    return {
        'status':'proposed; no HPG timing or launch', 'reference_job':'53643461',
        'reference_manifest_sha256':digest(REFERENCE/'manifest.json'), 'pinned_sources':source_pins(),
        'candidate_source_sha256':{name:digest(ROOT/name) for name in ('parallel_selector.cpp','probe_parallel.py','build.sh')},
        'fresh_seeds':list(SEEDS),'generated_byte_hashes':{str(s):sha256(engine.generated(s).tobytes()).hexdigest() for s in SEEDS},
        'arms':list(ARMS),'parallel_min_rows':PARALLEL_AT,'williams_order_per_seed':{
            str(seed): [list(WILLIAMS[(index+seed_idx) % 4]) for index in range(4)]
            for seed_idx,seed in enumerate(SEEDS)},
        'williams_cycle_repeats':3,'paired_blocks_per_seed':TRIALS,'warmup_steps':WARMUP,'timed_steps':TIMED,
        'quality_gate':'Every update matches native exactly on ordered route support, scores, weights, logits, input/parameter gradients, model and Adam state. Exact whole-batch C++ fallback reasons for adversarial shards.',
        'timing_gate':'For each of four seeds, parallel saves >=5% of paired native whole-step time, with at least 9/12 positive paired blocks and median saving >2 MAD. Against serial guard also require 9/12 positive blocks and median saving >2 MAD. Prerecorded indices are diagnostic only.',
        'design':'Two physical cores on same AMD node/socket/NUMA, PyTorch pool initialized on the shared two-core allocation, then apply unchanged caller and helper placement across all arms. Keep helper sleeping between launches, report uninstrumented monotonic wall time and process CPU separately; warmup and audit outside timed updates. Record raw per-block order, masks and helper completion counts.',
        'scope':'Generated byte data only. No corpus, learned checkpoint, broad throughput claim or default wiring.',
    }


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--report',type=Path,default=ROOT/'smoke.json')
    p.add_argument('--helper-cpu',type=int,default=-1)
    p.add_argument('--steps',type=int,default=76)
    a=p.parse_args()
    pins=source_pins()
    linux = platform.system() == 'Linux'
    allowed = os.sched_getaffinity(0) if linux else None
    if linux:
        assert len(allowed) == 2 and a.helper_cpu in allowed, 'Allocate two CPUs and select one as helper'
        cpu_dirs = [Path(f'/sys/devices/system/cpu/cpu{cpu}') for cpu in sorted(allowed)]
        topology = [path/'topology' for path in cpu_dirs]
        assert len({(path/'core_id').read_text() for path in topology}) == 2
        assert len({(path/'physical_package_id').read_text() for path in topology}) == 1
        assert len({tuple(sorted(node.name for node in path.glob('node[0-9]*'))) for path in cpu_dirs}) == 1
    else:
        assert a.helper_cpu == -1, 'Explicit worker affinity is available on Linux'
    torch.set_num_interop_threads(1)
    engine.study.configure(2)
    assert torch.get_num_threads() == 2 and torch.get_num_interop_threads() == 1
    torch.set_flush_denormal(False)
    caller = None
    if linux:
        torch.ones(262144).sigmoid_()  # Initialize the Torch pool inside the allocated mask.
        caller = next(iter(allowed-{a.helper_cpu}))
    library=ROOT/'selector.so'
    with Selector(library,a.helper_cpu) as selector:
        if linux:
            os.sched_setaffinity(0, {caller})
            assert os.sched_getaffinity(0) == {caller}
        serial, serial_counts=guard_with(selector.serial)
        parallel, parallel_counts=guard_with(selector.parallel)
        edge=direct(serial,parallel,(serial_counts,parallel_counts))
        worker_checks = execution_fixtures(selector)
        dispatch_direct={name:dict(value) for name,value in (('serial',serial_counts),('parallel',parallel_counts))}
        s0,p0,w0=serial_counts.copy(),parallel_counts.copy(),selector.calls.copy()
        helper_before = selector.helper_calls()
        matched=matched_training(SMOKE_SEED,serial,parallel,a.steps)
        assert serial_counts-s0==parallel_counts-p0=={'specialized':a.steps}
        assert selector.calls-w0=={'parallel_requested':a.steps}
        assert selector.helper_calls()-helper_before == a.steps
        a.report.write_text(json.dumps({'protocol':'kam-generated-parallel-top-four-probe-v1',
            'platform':platform.platform(),'machine':platform.machine(),'torch':str(torch.__version__),
            'threads':torch.get_num_threads(),'interop':torch.get_num_interop_threads(),
            'verified_helper_cpu':selector.observed_helper_cpu,'requested_cpu_affinity':a.helper_cpu,
            'verified_caller_cpu':caller, 'allocated_cpu_mask':sorted(allowed) if linux else None,
            'frozen_reference_sources_sha256':pins,'binary_sha256':digest(library),'direct':edge,
            'fixture_dispatch':dispatch_direct,'guard_parallel_dispatch':dict(selector.calls),
            'completed_helper_calls':selector.helper_calls(),'worker_fixtures':worker_checks,
            'matched_training':matched},
            indent=2,sort_keys=True,allow_nan=False)+'\n')
    (ROOT/'proposed-timing-manifest.json').write_text(json.dumps(proposal(),indent=2,sort_keys=True)+'\n')


if __name__=='__main__':
    main()
