#!/usr/bin/env python3
"""Compare exact sparse diagnostics with one batched per-row distinct count."""

import argparse
from collections import Counter
from hashlib import sha256
import inspect
import json
import math
from pathlib import Path
import platform
from statistics import median
import struct
import subprocess
from time import perf_counter

import torch

from kam.memory.interface import RouteResult
from kam.memory import routers

PROTOCOL = "kam-exact-batched-route-diagnostics-pilot-v1"
OLD = routers.routing_diagnostics
OLD_LINE = "    unique_counts = torch.tensor([row.unique().numel() for row in route.indices], device=route.indices.device, dtype=weights.dtype)"
NEW_LINE = "    unique_counts = batched_distinct_counts(route.indices, weights.dtype)"
CASES = (
    (0,4,"diverse"), (1,1,"one"), (1,4,"diverse"), (1,4,"same"), (32,4,"same"),
    (32,4,"hot"), (512,4,"diverse"), (3072,4,"hot"), (8192,4,"hot"), (1024,32,"repeated"),
)
CUDA_CASES = tuple(row for row in CASES if row[:2] in ((1,4),(32,4),(3072,4),(8192,4)))


def batched_distinct_counts(indices, dtype):
    row_count, width = indices.shape
    if row_count == 0 or width <= 1:
        return torch.full((row_count,), width, dtype=dtype, device=indices.device)
    ordered = indices.sort(dim=-1).values
    boundaries = ordered[:,1:] != ordered[:,:-1]
    counts = boundaries.sum(dim=-1, dtype=torch.int64).add_(1)
    return counts.to(dtype=dtype)


def variant():
    source = inspect.getsource(OLD)
    assert source.count(OLD_LINE)==1
    namespace = {"torch":torch,"RouteResult":RouteResult,"batched_distinct_counts":batched_distinct_counts}
    exec(compile(source.replace(OLD_LINE,NEW_LINE),"<distinct-count-only-prototype>","exec"),namespace)
    return namespace["routing_diagnostics"]


NEW = variant()


def same_scalar(a,b):
    # Diagnostics return Python floats; preserve signed zero and finite float bits.
    return (math.isnan(a) and math.isnan(b)) or struct.pack("!d",a)==struct.pack("!d",b)


def indices_for(n,k,style,device):
    supports=max(32,k)
    g=torch.Generator().manual_seed(973801+n+k)
    if style=="diverse":
        indices=torch.rand((n,supports),generator=g).argsort(1)[:,:k]
    elif style=="one":
        indices=torch.zeros(n,k,dtype=torch.long)
    elif style=="same":
        indices=torch.arange(n)[:,None].expand(n,k)%supports
    elif style=="repeated":
        indices=torch.randint(min(7,supports),(n,k),generator=g)
    elif style=="hot":
        indices=torch.randint(supports,(n,k),generator=g)
        indices[:,::2]=0
    else:
        raise ValueError(style)
    return indices.to(device),supports


def weighted(indices,dtype,device,kind):
    n,width=indices.shape
    values=torch.arange(n*width,dtype=torch.float64).reshape(n,width)
    if kind=="dyadic":
        values=(values%9+1)/16.
    elif kind=="general":
        values=(values%29-4)/19.+1e-8
    elif kind=="extended":
        values=(values%13)/7.
        if values.numel():
            values.reshape(-1)[::7]=float("nan")
            values.reshape(-1)[2::7]=float("inf")
            values.reshape(-1)[4::7]=-0.
    else:
        raise ValueError(kind)
    return values.to(device=device,dtype=dtype)


def fixtures(device):
    matrices=[]
    shapes=[(0,0),(0,1),(0,4),(1,0),(4,0),(1,1),(3,1),(1,4),(4,4),(11,17),(41,32)]
    for n,k in shapes:
        style="hot" if k else "diverse"
        ids,num=indices_for(n,k,style,device)
        matrices.append((ids,num))
        if n and k:
            noncontiguous=torch.empty((n,k*2),dtype=torch.long,device=device)[:,::2]
            noncontiguous.copy_(ids)
            assert not noncontiguous.is_contiguous() or n*k==1
            matrices.append((noncontiguous,num))
    formats=(torch.float16,torch.bfloat16,torch.float32,torch.float64,torch.int32,torch.bool)
    checked=Counter()
    for ids,num in matrices:
        expected=torch.tensor([r.unique().numel() for r in ids],device=device,dtype=torch.float32)
        found=batched_distinct_counts(ids,torch.float32)
        torch.testing.assert_close(expected,found,rtol=0,atol=0)
        for dtype in formats:
            content=("dyadic", "general", "extended") if dtype.is_floating_point else ("dyadic", "general")
            if device=="cuda":
                content=("dyadic",) # Exact addends avoid noise from stock scatter_add atomics.
            for case in content:
                values=weighted(ids,dtype,device,case)
                if dtype.is_floating_point:
                    values.requires_grad_(True)
                route=RouteResult(ids,values,values,num)
                for override, threshold in ((None,1e-8),(0,0.),(num+3,.125)):
                    original=OLD(route,override,threshold)
                    other=NEW(route,override,threshold)
                    assert original.keys()==other.keys()
                    assert all(same_scalar(original[key],other[key]) for key in original),(ids.shape,dtype,case,original,other)
                    checked[str(dtype)]+=1
    # The route API only permits long source IDs; the helper itself handles the full signed range.
    wide=torch.tensor([[-2**63,2**63-1,0,-2**63],[1,1,1,1]],dtype=torch.long,device=device)
    torch.testing.assert_close(batched_distinct_counts(wide,torch.float32).cpu(),torch.tensor([3.,1.]),rtol=0,atol=0)
    # Keep the FP32 conversion before the mean as in the original diagnostics.
    sentinel=[16777217,16777218]
    converted=torch.tensor(sentinel,dtype=torch.float32,device=device)
    assert torch.equal(converted,torch.tensor(sentinel,dtype=torch.int64,device=device).to(torch.float32))
    return {"full_dictionary_cases":dict(checked),
            "counts_cast_to_float32_before_mean":True,"noncontiguous_and_zero_shape_checked":True}


def measure(fn, route, device, repeat):
    synchronize=torch.cuda.synchronize if device=="cuda" else lambda:None
    stream_ms=None
    synchronize()
    if device=="cuda":
        started_event,ended_event=(torch.cuda.Event(enable_timing=True) for _ in range(2))
        started_event.record()
    start=perf_counter()
    for _ in range(repeat):
        result=fn(route)
    if device=="cuda":
        ended_event.record()
    synchronize()
    elapsed=(perf_counter()-start)*1000/repeat
    if device=="cuda":
        stream_ms=started_event.elapsed_time(ended_event)/repeat
    assert isinstance(result,dict)
    return elapsed,stream_ms


def timing(device):
    records={}
    checks=CUDA_CASES if device=="cuda" else CASES
    for position,(n,k,style) in enumerate(checks):
        ids,supports=indices_for(n,k,style,device)
        weights=weighted(ids,torch.float32,device,"dyadic")
        route=RouteResult(ids,weights,weights,supports)
        for fn in (OLD,NEW):
            fn(route)
        if device=="cuda":
            repeated=1
        else:
            repeated=100 if n<=1 else 10 if n<=32 else 1
        elapsed={"row_unique":[],"batched_sort":[]}
        stream={key:[] for key in elapsed}
        for trial in range(7):
            order=(("row_unique",OLD),("batched_sort",NEW))
            for key,fn in (order if (position+trial)%2==0 else order[::-1]):
                wall,device_elapsed=measure(fn,route,device,repeated)
                elapsed[key].append(wall)
                if device_elapsed is not None:
                    stream[key].append(device_elapsed)
        m={key:median(v) for key,v in elapsed.items()}
        records[f"{n}x{k}-{style}"]={"iterations_per_block":repeated,
            "median_wall_ms_per_call":m,"wall_ms_per_call_samples":elapsed,
            "cuda_stream_ms_per_call_samples":stream if device=="cuda" else None,
            "wall_speedup":m["row_unique"]/m["batched_sort"]}
    return records


def manifest_hazards(repo):
    path="kam/memory/routers.py"
    current=sha256((repo/path).read_bytes()).hexdigest()
    found={}
    def pins(obj):
        if isinstance(obj,dict):
            direct=obj.get(path)
            if isinstance(direct,str) and len(direct)==64:
                yield direct
            for value in obj.values():
                yield from pins(value)
        elif isinstance(obj,list):
            for value in obj:
                yield from pins(value)
    for candidate in (repo/"results").rglob("*.json"):
        raw=candidate.read_bytes()
        if path.encode() in raw:
            entries=sorted(set(pins(json.loads(raw))))
            if entries:
                found[candidate.relative_to(repo).as_posix()]=entries
    commits=subprocess.check_output(["git","log","--diff-filter=AM","--format=%H","--",path],cwd=repo,text=True).splitlines()
    tags={}
    for commit in commits:
        source=subprocess.check_output(["git","show",f"{commit}:{path}"],cwd=repo)
        tags.setdefault(sha256(source).hexdigest(),commit)
    return {"source":path,"current_sha256":current,"current_pin_count":sum(current in a for a in found.values()),
            "all_result_provenance_paths":found,"example_exact_file_version_commits":tags,
            "scope":"explicit ordinary results JSON paths; compressed manifests and indirect revisions are additional provenance"}


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device",choices=("cpu","cuda"),default="cpu")
    parser.add_argument("--output",type=Path,required=True)
    parser.add_argument("--repo",type=Path)
    args=parser.parse_args()
    torch.set_num_threads(1)
    if args.device=="cuda":
        assert torch.cuda.get_device_name()=="NVIDIA L4"
    checks=fixtures(args.device)
    times=timing(args.device)
    result={"protocol":PROTOCOL,"torch":str(torch.__version__),"device":args.device,
        "platform":platform.platform(),"gpu":torch.cuda.get_device_name() if args.device=="cuda" else None,
        "router_source_sha256":sha256(Path(inspect.getfile(OLD)).read_bytes()).hexdigest(),
        "runner_sha256":sha256(Path(__file__).read_bytes()).hexdigest(),
        "fixtures":checks,"full_diagnostics_wall":times,
        "timing_scope":"Alternating matched blocks, one Torch CPU thread, full public diagnostics including scalar transfers and allocation."}
    if args.repo is not None:
        result["manifest_audit"]=manifest_hazards(args.repo)
    args.output.write_text(json.dumps(result,sort_keys=True,indent=2,allow_nan=False)+"\n")
