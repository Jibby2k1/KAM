#!/usr/bin/env python3
"""Transfer exact replay symbols for timing across different CPU runtimes."""

import argparse
from hashlib import sha256
from pathlib import Path
from platform import machine
from statistics import median
from time import perf_counter

import numpy as np

from kam_math_kl_protocol import write_json
from kam_mixed_capability_acquisition import ROOT, file_hash
from kam_prequential_archive_backoff import data
from kam_prequential_window_evidence import pins
from prepare_kam_qasper_sufficiency import read
from profile_kam_prequential_archive_backoff import BATCHES, staged, stepwise, verify

PROTOCOL = "kam-ld12-backoff-cross-cpu-v1"
SELF = "scripts/replay_kam_backoff_cross_cpu.py"


def freeze(work,preceding):
    origin = read(preceding)
    work.mkdir(parents=True,exist_ok=True)
    files = {}
    for key, signature in origin["panel_sha256"].items():
        material = data(key)
        assert pins(material)==signature
        symbols = material[0][:,:-1].copy()
        path=work/f"{key}.npy"
        np.save(path,symbols,allow_pickle=False)
        files[key]={"npy_sha256":file_hash(path),"raw_token_sha256":sha256(symbols.tobytes()).hexdigest(),
                    "shape":list(symbols.shape),"source_panel_sha256":signature}
    write_json(work/"manifest.json",{
        "protocol":PROTOCOL,"sources":origin["sources"] | {SELF:file_hash(ROOT/SELF)},
        "preceding_manifest_sha256":file_hash(preceding),"files":files,"settings":origin["settings"],
        "batches":BATCHES,"tolerance":origin["tolerance"],
    })


def run(work):
    f=work/"manifest.json"
    lock=read(f)
    assert lock["protocol"]==PROTOCOL and all(file_hash(ROOT/p)==h for p,h in lock["sources"].items())
    rng=np.random.default_rng(999223)
    results={}
    for name,entry in lock["files"].items():
        path=work/f"{name}.npy"
        assert file_hash(path)==entry["npy_sha256"]
        original=np.load(path,allow_pickle=False)
        assert list(original.shape)==entry["shape"] and original.dtype==np.uint8
        assert sha256(original.tobytes()).hexdigest()==entry["raw_token_sha256"]
        native=data(name)
        exact=np.array_equal(native[0][:,:-1],original)
        result={}
        for size in lock["batches"]:
            subset=original[:size]
            times={"staged":[],"fused":[]}
            calls={"staged":staged,"fused":stepwise}
            traces={}
            for _ in range(5):
                for key in rng.permutation(tuple(calls)):
                    start=perf_counter()
                    traces[key]=calls[key](subset,lock["settings"])
                    times[key].append(perf_counter()-start)
            error=verify(traces["staged"],traces["fused"])
            medians={k:median(v) for k,v in times.items()}
            result[str(size)]={"same_alarms_and_reactivations":True,"max_probability_error":error,
                               "median_seconds":medians,"fractional_saving":1-medians["fused"]/medians["staged"],
                               "seconds":times}
        results[name]={"runtime_regenerated_full_panel_equal":pins(native)==entry["source_panel_sha256"],
                       "runtime_regenerated_visible_tokens_equal":bool(exact),"cases":result}
    info=Path("/proc/cpuinfo")
    model=None
    if info.is_file():
        model=next((line.split(":",1)[1].strip() for line in info.read_text().splitlines()
                    if line.startswith("model name")),None)
    write_json(work/"result.json",{
        "protocol":PROTOCOL,"manifest_sha256":file_hash(f),"machine":machine(),"cpu_model":model,
        "numpy":np.__version__,"results":results,"full_probability_buffers":{"reference":3,"fused":1},
        "timing_scope":"single-thread warm replay with forecast and decision output allocation on transferred exact symbols",
    })


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("phase",choices=("freeze","run"))
    p.add_argument("work",type=Path)
    p.add_argument("--preceding",type=Path)
    a=p.parse_args()
    if a.phase=="freeze":
        freeze(a.work,a.preceding)
    else:
        run(a.work)
