"""Audit and time scalar-geometry acceptance kernels with matched inputs."""
from argparse import ArgumentParser
import ctypes
from hashlib import sha256
import importlib.util
import json
from pathlib import Path
from statistics import median
from time import perf_counter_ns

import numpy as np


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def load_observations(path, expected):
    assert digest(path)==expected
    spec=importlib.util.spec_from_file_location("angle_reference_fixtures",path)
    module=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def open_kernel(path):
    library=ctypes.CDLL(str(path))
    kernel=library.angle_pair
    kernel.argtypes=[ctypes.c_void_p,ctypes.c_size_t,ctypes.c_int,ctypes.c_void_p]
    kernel.restype=ctypes.c_int
    return kernel


def run(kernel,factors,method,buffer=None):
    assert factors.dtype==np.float64 and factors.flags.c_contiguous
    if buffer is None:
        buffer=np.empty(len(factors),dtype=np.uint8)
    count=kernel(factors.ctypes.data,len(factors),method,buffer.ctypes.data)
    return buffer,count


def edges():
    rng=np.random.default_rng(53369)
    count=2400
    parts=np.empty((count,2,5),dtype=np.float64)
    parts[:,:,1:3]=rng.uniform(.5,3.,size=(count,2,2))
    angle_r=rng.uniform(.02,np.pi/2-.02,size=(count,2))
    angle_s=np.pi/2-angle_r
    angle_s[:count//2]*=.5
    nx,na=parts[:,:,1],parts[:,:,2]
    parts[:,:,3]=nx*np.sin(angle_r)
    parts[:,:,4]=na*np.sin(angle_s)
    limit=np.sin(np.minimum(np.pi/2,angle_r+angle_s+1e-11))
    candidates=np.stack([limit,np.nextafter(limit,0),np.nextafter(limit,1)])
    index=np.indices(limit.shape)[0]%3
    parts[:,:,0]=nx*na*np.take_along_axis(candidates,index[None],axis=0)[0]
    return parts


def build(module,seed,width,count,eps,mode):
    q,a,d,b,_,_,r=module.observations(seed,width,eps,count,mode)

    def encode(x,anchor,rx,ra):
        return np.stack([module.dot(x,anchor),module.norm(x),module.norm(anchor),
                         np.full(count,rx),np.full(count,ra)],axis=-1)

    start=perf_counter_ns()
    factors=np.ascontiguousarray(np.stack([encode(q,a,r["query"],r["query_anchor"]),
                           encode(d,b,r["paired_key"],r["key_anchor"])],axis=1))
    setup_ms=(perf_counter_ns()-start)/1e6
    expected=module.certificates(q,a,r["query"],r["query_anchor"])[2].astype(np.uint8)
    expected+=2*module.certificates(d,b,r["paired_key"],r["key_anchor"])[2].astype(np.uint8)
    return factors,expected,setup_ms


def time_block(kernel,series,seed):
    order=np.random.default_rng(seed)
    all_times=[[],[]]
    buffers=[np.empty(len(x),dtype=np.uint8) for x in series]
    for method in (0,1):
        for f,o in zip(series,buffers):
            run(kernel,f,method,o)
    for trial in range(7):
        for method in order.permutation(2):
            start=perf_counter_ns()
            for _ in range(8):
                for factors,buffer in zip(series,buffers):
                    run(kernel,factors,int(method),buffer)
            elapsed=(perf_counter_ns()-start)/8/len(series)/1e6
            all_times[method].append(elapsed)
    ratios=[b/a for a,b in zip(*all_times)]
    return dict(reference_ms=all_times[0],algebra_ms=all_times[1],median_ratio=median(ratios))


def main(output,lib,source):
    work=Path(__file__).resolve().parent
    lock_path=work/"lock.json"
    lock=json.loads(lock_path.read_bytes())
    assert digest(work/"protocol.json")==lock["protocol_sha256"] and digest(Path(__file__))==lock["code_sha256"]
    assert digest(work/"angle.cc")==lock["cpp_sha256"]
    module=load_observations(source,lock["fixture_sha256"])
    kernel=open_kernel(lib)
    jobs=[]
    synthetic=edges()
    ref,_=run(kernel,synthetic,0)
    proposal,n=run(kernel,synthetic,1)
    assert np.array_equal(ref,proposal)
    assert n>0
    total=len(synthetic)
    for width in (16,64):
        for count in (4096,16384):
            cases=[]
            setup=[]
            fallbacks=0
            for seed in (972109,972113,972137):
                for epsilon,mode in ((.4,"isotropic"),(.8,"axis_adverse"),(.4,"shared_key_noise")):
                    factors,expected,prep=build(module,seed,width,count,epsilon,mode)
                    original,_=run(kernel,factors,0)
                    accelerated,rare=run(kernel,factors,1)
                    assert np.array_equal(original,accelerated)
                    assert np.array_equal(original,expected)
                    fallbacks+=rare
                    cases.append(factors)
                    setup.append(prep)
                    total+=count
            timed=time_block(kernel,cases,width+count)
            jobs.append(dict(width=width,batch=count,pairs=sum(map(len,cases)),fallback_factors=fallbacks,
                             shared_stats_ms_median=median(setup),**timed))
    passed=all(row["median_ratio"]<=.85 for row in jobs)
    payload=dict(lock_sha256=digest(lock_path),cases=jobs,edge_pairs=len(synthetic),edge_fallbacks=n,
                 checked_pairs=total,passed=bool(passed),binary_sha256=digest(lib))
    with output.open("x") as f:
        f.write(json.dumps(payload,indent=2,sort_keys=True)+"\n")
    print(json.dumps(dict(primary=passed,checked=total,edge_fallbacks=n,
                          ratios=[row["median_ratio"] for row in jobs]),sort_keys=True))


if __name__=="__main__":
    parser=ArgumentParser(description=__doc__)
    parser.add_argument("output",type=Path)
    parser.add_argument("library",type=Path)
    parser.add_argument("fixture",type=Path)
    a=parser.parse_args()
    main(a.output,a.library,a.fixture)
