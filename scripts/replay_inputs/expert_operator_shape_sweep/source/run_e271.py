"""Generated exactness and complete lookup-adjoint timing over registered shapes."""

from argparse import ArgumentParser
from hashlib import sha256
from itertools import product
import json
import os
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from fixed_expert import fixed_oracle
from readiness_e258 import bits, require, timed_block, timing_stats


STUDY = 'kam-e271-expert-fixed-order-operator-shape-sweep-v1'
PARENT_HASH = 'bb301e0c4323d7f844dd3b57b1e7e1721568ecb7218c434dba53b26fc505430f'
BANKS = (32,128)
FEATURES = (31,32,33,48,64,128)
SLOTS = (4096,20480)
LAYOUTS = ('diverse','hot')


class StableGather(torch.autograd.Function):
    @staticmethod
    def forward(ctx, values, ids):
        ctx.save_for_backward(ids)
        ctx.bank, ctx.features = values.shape
        return values[ids]

    @staticmethod
    def backward(ctx, upstream):
        from fixed_expert_triton import run
        ids, = ctx.saved_tensors
        return run(torch, ids, upstream, ctx.bank, ctx.features), None


def generated(bank, features, slots, layout, device):
    seed = 271017 + bank * 4096 + features * 7 + slots + (layout == 'hot')
    generator = torch.Generator().manual_seed(seed)
    tokens = slots // 4
    routes = torch.randn(tokens, bank, generator=generator).topk(4).indices if layout == 'diverse' else None
    if routes is None:
        others = torch.randn(tokens, bank-1, generator=generator).topk(3).indices + 1
        routes = torch.cat((torch.zeros(tokens,1,dtype=torch.long),others), dim=1)
    locations = torch.argwhere(routes.flatten() == int(routes.flatten()[0])).flatten()
    require(len(locations) >= 4, 'not enough same-support coordinates to see rounding')
    upstream = torch.randn(tokens, 4, features, generator=generator)
    flat = upstream.reshape(slots, features)
    flat[:,0:4] = 0
    flat[locations[0:3],0] = torch.tensor([2.**24, 1., -2.**24])
    flat[locations[3],1] = 2.**-149
    flat[:,2] = -0.
    value = (torch.randn(bank,features,generator=generator) / 4).to(device).requires_grad_()
    return routes.to(device), upstream.to(device), value, int(routes.flatten()[0])


def op(values, routes, dy, candidate):
    g = StableGather.apply(values, routes) if candidate else values[routes]
    delta, = torch.autograd.grad(g, values, dy)
    return g.detach(), delta.detach()


def evaluate_case(bank, features, slots, layout, offset):
    from fixed_expert_triton import run

    ids, upstream, value, probe = generated(bank, features, slots, layout, 'cuda')
    oracle = fixed_oracle(upstream, ids, bank=bank).to('cuda')
    require(int(oracle[probe,1].reshape(1).view(torch.int32).item()) == 1
            and oracle[probe,0] == 0 and not torch.signbit(oracle[probe,2]), 'independent signed/order fixture failed')
    expected = op(value,ids,upstream,False)
    repeat = all(all(bits(x,y) for x,y in zip(expected,op(value,ids,upstream,False),strict=True)) for _ in range(4))
    torch.cuda.synchronize()
    start = perf_counter()
    trial, ptx = run(torch, ids, upstream, bank, features, return_ptx=True)
    torch.cuda.synchronize()
    initial_call = perf_counter() - start
    observed = op(value,ids,upstream,True)
    finite = all(bool(x.isfinite().all()) for x in (*expected, *observed, trial, oracle))
    forward_equal = bits(expected[0], observed[0])
    prescribed_add = 'add.rn.f32' in ptx
    stable_stock = bits(expected[1],oracle)
    stable_fixed = bits(trial,oracle) and bits(observed[1],oracle)
    equal = bits(expected[1],observed[1])
    checks = {'exact_stock_repeats':repeat,'stock_equals_independent':stable_stock,'fixed_equals_independent':stable_fixed,
              'fixed_gather_exact':forward_equal,'fixed_gradient_equals_stock':equal,'round_to_nearest_ptx':prescribed_add,
              'all_original_candidate_oracle_values_finite':finite}
    report = {'bank':bank,'features':features,'flat_slots':slots,'layout':layout,'max_collisions':int(ids.flatten().bincount(minlength=bank).max()),
              'checks':checks,'exact_timing_admitted':all(checks.values()),'fixed_first_call_s':initial_call,
              'fixed_ptx_sha256':sha256(ptx.encode()).hexdigest(),'timing':None,'practical_10_percent':None}
    if not report['exact_timing_admitted']:
        return report
    modes = {'stock':False, 'fixed':True}
    for candidate in modes.values():
        for _ in range(3):
            op(value,ids,upstream,candidate)
    clocks = {mode:[] for mode in modes}
    for i in range(5):
        order = tuple(modes) if (i+offset)%2 == 0 else tuple(reversed(modes))
        for mode in order:
            action = lambda _x,_y: op(value, ids, upstream, modes[mode])
            clocks[mode].append(timed_block(action,[(None,None)]*16))
    # Recheck the measured workload after late timing rather than assume the repeats are exact.
    require(all(bits(a,b) for a,b in zip(expected,op(value,ids,upstream,True),strict=True)), 'post-timing numerical drift')
    report['timing'] = timing_stats(clocks)
    report['raw_timing_blocks'] = clocks
    report['practical_10_percent'] = report['timing']['wall_ms_per_update']['paired_median_fractional_savings'] >= .10
    return report


def write(path, data):
    raw = json.dumps(data,sort_keys=True,separators=(',', ':'),allow_nan=False).encode()+b'\n'
    with path.open('xb') as f:
        f.write(raw)
    print(sha256(raw).hexdigest())


def run(args):
    import triton

    raw = args.prior.read_bytes()
    require(sha256(raw).hexdigest() == PARENT_HASH and json.loads(raw)['exact_gates_passed'], 'original E258 release rejected')
    require(torch.cuda.is_available() and torch.cuda.device_count() == 1 and torch.cuda.get_device_name() == 'NVIDIA L4'
            and torch.version.cuda == '12.8' and torch.__version__ == '2.8.0+cu128' and triton.__version__ == '3.4.0', 'wrong locked L4 stack')
    torch.set_num_threads(1)
    torch.cuda.reset_peak_memory_stats()
    begin = perf_counter()
    report = []
    for i,(bank,features,slots,layout) in enumerate(product(BANKS,FEATURES,SLOTS,LAYOUTS)):
        report.append(evaluate_case(bank,features,slots,layout,i))
        require(perf_counter()-begin <= 300 and torch.cuda.max_memory_reserved() <= 6<<30, 'registered resource cap exceeded')
    admission = [r for r in report if r['bank'] == 32 and r['features'] == 48 and r['flat_slots'] == 20480]
    require(len(admission)==2 and all(r['exact_timing_admitted'] for r in admission), 'E258-compatible shape did not remain exact')
    require(len(report)==48, 'wrong complete registration')
    write(args.output/'aggregate.json',{'study':STUDY,'generated_only':True,'gpu':'NVIDIA L4','cells':report,
          'exact_cells':sum(r['exact_timing_admitted'] for r in report),'speed_cells':sum(r['practical_10_percent'] is True for r in report),
          'peak_cuda_bytes':{'allocated':torch.cuda.max_memory_allocated(),'reserved':torch.cuda.max_memory_reserved()},
          'application_seconds':perf_counter()-begin,'status':'complete-generated-shape-sweep'})


def fixture():
    torch.set_num_threads(1)
    require(len(tuple(product(BANKS,FEATURES,SLOTS,LAYOUTS))) == 48, 'registration census mismatch')
    for feature, layout in product(FEATURES,LAYOUTS):
        ids,dy,value,index = generated(32,feature,4096,layout,'cpu')
        expected = fixed_oracle(dy,ids,bank=32)
        np.testing.assert_array_equal(expected[index,:3].numpy().view(np.int32),np.array([0,1,0],dtype=np.int32))
        baseline = op(value,ids,dy,False)
        require(bits(baseline[0],value.detach()[ids]) and bits(baseline[1],expected), 'CPU baseline or oracle shape mismatch')
        require(torch.all(torch.diff(ids.sort().values,dim=-1)>0).item(), 'route lost distinct members')
    print(json.dumps({'study':STUDY,'generated_only':True,'fixture_cells':12,'registered_gpu_cells':48,'passed':True},sort_keys=True,separators=(',', ':')))


if __name__ == '__main__':
    os.umask(0o077)
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('--prior',type=Path)
    parser.add_argument('--output',type=Path)
    parser.add_argument('--fixture',action='store_true')
    args = parser.parse_args()
    if args.fixture:
        fixture()
    else:
        if args.prior is None or args.output is None:
            parser.error('run requires --prior and --output')
        args.output.mkdir(mode=0o700)
        try:
            run(args)
        except (ValueError,OSError,RuntimeError,AssertionError,ImportError) as failure:
            write(args.output/'stop.json',{'study':STUDY,'passed':False,'generated_only':True,'timing_promoted':False,
                  'type':type(failure).__name__,'reason':str(failure)[:400]})
            raise
