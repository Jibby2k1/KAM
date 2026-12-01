"""Compare cached scaling with pre-normalized keys and guarded ordered ranking."""
import argparse
import hashlib
import importlib.util
import itertools
import json
from pathlib import Path
from statistics import median
from time import perf_counter_ns

import numpy as np


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_top_selector(path, expected):
    assert sha(path)==expected
    spec=importlib.util.spec_from_file_location("known_stable_selector",path)
    module=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.partial_stable_descending


def build(seed, n, width, mode):
    rng=np.random.default_rng(seed)
    base=rng.normal(size=width).astype(np.float32)
    if mode=="quantized":
        keys=rng.integers(-3,4,size=(n,width)).astype(np.float32)
    else:
        keys=rng.standard_normal((n,width),dtype=np.float32)
    if mode=="top_near_ties":
        keys[:96]=base + rng.standard_normal((96,width),dtype=np.float32)*np.float32(2e-6)
        keys[::3][:32]=keys[0]
    started=perf_counter_ns()
    key_norm=np.linalg.norm(keys.astype(np.float64),axis=1)
    inverse=np.asarray(1/key_norm,dtype=np.float32)
    norm_build=perf_counter_ns()-started
    started=perf_counter_ns()
    normalized=keys*inverse[:,None]
    normalized_build=perf_counter_ns()-started
    assert np.max(np.linalg.norm(keys.astype(np.float64)*inverse[:,None],axis=1))<1.000001
    assert np.all(np.isfinite(normalized)) and np.min(key_norm)>0
    return rng, base,keys,inverse, normalized,norm_build,normalized_build


def make_batches(rng,base,batch,width,mode):
    queries=[]
    for _ in range(10):
        if mode=="quantized":
            q=rng.integers(-3,4,size=(batch,width)).astype(np.float32)
        elif mode=="top_near_ties":
            q=base + rng.standard_normal((batch,width),dtype=np.float32)*np.float32(.05)
        else:
            q=rng.standard_normal((batch,width),dtype=np.float32)
        queries.append(q)
    return queries


def paired_reference(q, keys, inverse):
    return (q @ keys.T) * inverse


def rank(rows,k,select):
    return np.stack([select(scores,k) for scores in rows])


def guard_checked(q, approximation, k, select):
    width=q.shape[1]
    unit=np.float64(2**-24)
    gamma=(width+2)*unit/(1-(width+2)*unit)
    budget=2.05*gamma*np.linalg.norm(q.astype(np.float64),axis=1)
    # The extra row tests the boundary, and all previous gaps test order inside the prefix.
    candidates=rank(approximation,k+1,select)
    values=np.take_along_axis(approximation,candidates,axis=1).astype(np.float64)
    min_gap=(values[:,:-1]-values[:,1:]).min(axis=1)
    return candidates[:,:k], min_gap>2*budget, budget


def compact(arr):
    return [float(min(arr)),float(median(arr)),float(max(arr))]


def work_cell(qs,keys,inverse,normalized,k,select,seed):
    def baseline(q):
        return rank(paired_reference(q,keys,inverse),k,select)

    def unchecked(q):
        return rank(q @ normalized.T,k,select)

    def guarded(q):
        ranked,passes,budget=guard_checked(q,q @ normalized.T,k,select)
        return ranked if np.all(passes) else baseline(q)

    acceptance=0
    batch_accept=0
    unchecked_mismatch=0
    unchecked_membership_changes=0
    maximum_error=0
    maximum_bound_fraction=0
    for q in qs:
        reference=paired_reference(q,keys,inverse)
        pre=q@normalized.T
        predicted,pass_rows,allowed=guard_checked(q,pre,k,select)
        difference=np.abs(reference.astype(np.float64)-pre)
        maximum_error=max(maximum_error,float(np.max(difference)))
        maximum_bound_fraction=max(maximum_bound_fraction,float(np.max(difference/allowed[:,None])))
        assert np.all(difference<=allowed[:,None])
        reference_ranks=rank(reference,k,select)
        assert np.array_equal(predicted[pass_rows],reference_ranks[pass_rows])
        assert np.array_equal(guarded(q),reference_ranks)
        acceptance+=int(pass_rows.sum())
        batch_accept+=int(np.all(pass_rows))
        unchecked_mismatch+=int(np.count_nonzero(np.any(predicted!=reference_ranks,axis=1)))
        unchecked_membership_changes+=int(np.count_nonzero(np.any(np.sort(predicted,axis=1)!=np.sort(reference_ranks,axis=1),axis=1)))
    ways={"baseline":baseline,"unchecked":unchecked,"guarded":guarded}
    for method in ways.values():
        for q in qs[:3]:
            method(q)
    timing={name:[] for name in ways}
    rng=np.random.default_rng(seed+211)
    for cycle in range(9):
        picked=[qs[int(i)] for i in rng.choice(len(qs),size=4,replace=False)]
        for name in rng.permutation(list(ways)):
            start=perf_counter_ns()
            for q in picked:
                ways[name](q)
            timing[name].append((perf_counter_ns()-start)/len(picked)/1e6)
    ratio={name:compact([trial/ref for trial,ref in zip(ts,timing["baseline"])])
           for name,ts in timing.items() if name!="baseline"}
    return dict(queries_total=sum(len(q) for q in qs),valid_rows=acceptance,valid_batches=batch_accept,
                unchecked_rank_changes=unchecked_mismatch,unchecked_membership_changes=unchecked_membership_changes,
                max_score_discrepancy=maximum_error,largest_certified_error_fraction=maximum_bound_fraction,
                timing_ms=timing,timing_median_ms={name:median(times) for name,times in timing.items()},
                paired_runtime_ratio_min_median_max=ratio)


def main(out, selector_path):
    root=Path(__file__).resolve().parent
    manifest=json.loads((root/"lock.json").read_bytes())
    plan_path=root/"protocol.json"
    assert sha(plan_path)==manifest["protocol_sha256"] and sha(Path(__file__))==manifest["code_sha256"]
    select=load_top_selector(selector_path,manifest["selector_sha256"])
    plan=json.loads(plan_path.read_bytes())
    axes=plan["axes"]
    width=axes["width"]
    records=[]
    cache=[]
    for index,(n,mode) in enumerate(itertools.product(axes["stores"],axes["modes"])):
        seed=904093+13*index
        rng,base,keys,inverse,normalized,norm_build,normalized_build=build(seed,n,width,mode)
        cache.append(dict(store=n,mode=mode,norm_setup_ms=norm_build/1e6,normalized_setup_ms=normalized_build/1e6,
                          original_key_bytes=keys.nbytes,norm_bytes=inverse.nbytes,additional_cache_bytes=normalized.nbytes))
        for batch in axes["queries_per_batch"]:
            qs=make_batches(rng,base,batch,width,mode)
            for k in axes["prefix"]:
                result=work_cell(qs,keys,inverse,normalized,k,select,seed+batch)
                records.append(dict(store=n,mode=mode,batch=batch,k=k,**result))
    chosen=[cell for cell in records if cell["mode"]=="continuous" and cell["store"] in (4096,16384)
            and cell["batch"] in (8,32) and cell["k"]==64]
    assert len(chosen)==4
    passed=all(x["paired_runtime_ratio_min_median_max"]["guarded"][1]<=.90 for x in chosen)
    print("primary",passed,"checks",sum(r["queries_total"] for r in records),
          "unchecked_mismatch",sum(r["unchecked_rank_changes"] for r in records))
    with out.open("x") as handle:
        handle.write(json.dumps(dict(protocol_sha256=sha(plan_path),lock_sha256=sha(root/"lock.json"),
                                     primary_gate=passed,environment=dict(arch="arm64",numpy=np.__version__),
                                     cells=records,cache=cache),indent=2,sort_keys=True)+"\n")


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output",type=Path)
    parser.add_argument("selector",type=Path)
    args=parser.parse_args()
    main(args.output,args.selector)
