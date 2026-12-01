#!/usr/bin/env python3
"""Compare grouped scalar retrieval with the already batched route diagnostics."""

import argparse
from contextlib import contextmanager
from hashlib import sha256
import inspect
import json
import math
from pathlib import Path
import platform
from statistics import median
import struct

import torch

import profile_kam_route_diagnostics_vectorized as base

PROTOCOL = "kam-exact-grouped-route-diagnostic-transfer-v1"
BASE = base.NEW
COMMON = inspect.getsource(base.OLD).replace(base.OLD_LINE,base.NEW_LINE)


def grouped():
    assert COMMON.count("    return {\n") == 1
    replacement = '''    floating = torch.stack((
        entropy.detach(),
        effective.mean().detach(),
        1.0 / probabilities.square().sum().clamp_min(1e-12),
        (counts <= dead_threshold).float().mean().detach(),
        load_balance.detach(),
        duplicate_fraction,
        used.float().mean().detach(),
    ))
    used_count = used.sum()
    ent, eff, global_eff, dead, load, duplicates, active = floating.cpu().tolist()
    return {
        "routing_entropy": ent,
        "effective_support_count": eff,
        "global_effective_support_count": global_eff,
        "dead_support_fraction": dead,
        "load_balance_error": load,
        "load_balance": load,
        "duplicate_fraction": duplicates,
        "tokens_per_support": float(route.indices.numel() / max(num_supports, 1)),
        "tokens_per_used_support": float(route.indices.shape[0] / max(int(used_count), 1)),
        "active_support_fraction": active,
    }
'''
    code = COMMON[:COMMON.index("    return {\n")]+replacement
    namespace = {"torch":torch,"RouteResult":base.RouteResult,"batched_distinct_counts":base.batched_distinct_counts}
    exec(compile(code,"<grouped-diagnostic-transfer>","exec"),namespace)
    return namespace["routing_diagnostics"]


GROUPED = grouped()


@contextmanager
def swap_fixture_functions():
    original = base.OLD,base.NEW
    base.OLD,base.NEW = BASE,GROUPED
    try:
        yield
    finally:
        base.OLD,base.NEW = original


def exact_fixture(device):
    default = torch.get_default_dtype()
    try:
        torch.set_default_dtype(torch.float32)
        with swap_fixture_functions():
            inherited=base.fixtures(device)
        torch.set_default_dtype(torch.float64)
        default64_count = 0
        for n,k,style in base.CASES:
            ids,supports=base.indices_for(n,k,style,device)
            for dtype in (torch.float16,torch.bfloat16,torch.float32,torch.float64,torch.int32,torch.bool):
                content="dyadic" if device=="cuda" or not dtype.is_floating_point else "extended"
                vals=base.weighted(ids,dtype,device,content)
                pre=base.RouteResult(ids,vals,vals,supports)
                old,new=BASE(pre),GROUPED(pre)
                assert all(base.same_scalar(old[key],new[key]) for key in old)
                default64_count+=1
    finally:
        torch.set_default_dtype(default)

    ids = torch.tensor([[0,1,1,2], [2,0,0,1]],dtype=torch.long,device=device)
    negative_zero = torch.zeros((2,4),dtype=torch.float32,device=device)
    route = base.RouteResult(ids,negative_zero,negative_zero,3)
    old,new = BASE(route),GROUPED(route)
    assert math.copysign(1.,old["routing_entropy"])==math.copysign(1.,new["routing_entropy"])==-1.
    assert all(base.same_scalar(old[key],new[key]) for key in old)

    payloads = torch.tensor([0,-2147483648,2139095040,-8388608,2143294004,-4194253],
                            dtype=torch.int32).view(torch.float32).to(device)
    serial = [float(q) for q in payloads]
    packed = torch.stack(tuple(payloads)).cpu().tolist()
    assert all(base.same_scalar(a,b) for a,b in zip(serial,packed,strict=True))
    nonfinite_payload_match = [struct.pack("!d",a)==struct.pack("!d",b) for a,b in zip(serial,packed,strict=True)]
    assert all(nonfinite_payload_match)

    integers = []
    for n in (0,1,2**24+1,2**53+1,2**63-1):
        t = torch.tensor(n,dtype=torch.int64,device=device)
        assert int(t)==int(t.cpu().item())==n
        division = float(17/max(int(t),1))
        assert struct.pack("!d",division)==struct.pack("!d",17/max(n,1))
        integers.append({"used_int64":n,"host_division":division})
    assert int(torch.tensor(2**24+1,dtype=torch.int64,device=device).float())!=2**24+1
    return {"previous_batched_reference_fixtures":inherited,"additional_default_float64_comparisons":default64_count,
            "all_zero_weights_routing_entropy_preserved_negative_zero":True,
            "+0_-0_infinities_and_nan_payloads_match_bitwise":nonfinite_payload_match,
            "used_count_and_host_division_checks":integers}


def timing(device):
    records = {}
    for i,(n,k,style) in enumerate(base.CUDA_CASES if device=="cuda" else base.CASES):
        ids,supports = base.indices_for(n,k,style,device)
        weights = base.weighted(ids,torch.float32,device,"dyadic")
        route = base.RouteResult(ids,weights,weights,supports)
        planned = (("batched_sort_serial_scalars",BASE),("batched_sort_grouped_scalars",GROUPED))
        for _, fn in planned:
            fn(route)
        reps = (1 if device=="cuda" else 180 if n<=32 else 20)
        wall, stream = ({name:[] for name,_ in planned} for _ in range(2))
        for repeat in range(9):
            for name, fn in (planned if (repeat+i)%2==0 else planned[::-1]):
                elapsed, cuda_ms = base.measure(fn,route,device,reps)
                wall[name].append(elapsed)
                if cuda_ms is not None:
                    stream[name].append(cuda_ms)
        med = {name:median(v) for name,v in wall.items()}
        records[f"{n}x{k}-{style}"]={"median_wall_ms_per_call":med,
            "wall_ms_per_call_samples":wall,"cuda_stream_samples":stream if device=="cuda" else None,
            "iterations_per_block":reps,"wall_speedup":med[planned[0][0]]/med[planned[1][0]]}
    return records


def hash_file(path):
    return sha256(Path(path).read_bytes()).hexdigest()


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device",choices=("cpu","cuda"),default="cpu")
    parser.add_argument("--output",type=Path,required=True)
    args=parser.parse_args()
    torch.set_num_threads(1)
    if args.device=="cuda":
        assert torch.cuda.get_device_name()=="NVIDIA L4"
    result={"protocol":PROTOCOL,"torch":str(torch.__version__),"device":args.device,"platform":platform.platform(),
        "gpu":torch.cuda.get_device_name() if args.device=="cuda" else None,
        "router_source_sha256":hash_file(inspect.getfile(base.OLD)),"batched_sort_source_sha256":hash_file(base.__file__),
        "runner_sha256":hash_file(__file__),"fixture":exact_fixture(args.device),
        "full_diagnostics":timing(args.device),
        "scope":"Paired explicit diagnostic calls, same sort and numerical reductions; grouped FP32 values plus one intact int64 support count. Includes host receipt of all outputs."}
    args.output.write_text(json.dumps(result,sort_keys=True,indent=2,allow_nan=False)+"\n")
