#!/usr/bin/env python3
"""Replay cold compilation and matched warm variable-length prefill timings."""
import argparse
import json
from pathlib import Path

import numpy as np

from kam_adapter_preservation import SEEDS,digest
from kam_math_kl_protocol import write_json
from summarize_kam_causal_proxy_tiles import timing
from summarize_kam_evidence_pins import archive

PROTOCOL="kam-runtime-prefill-length-v1"
MODES=("protected","tail")
ENGINES=("fixed-length","runtime-length")


def read(path):
    return json.loads(path.read_text())


def summarize(k_path,m_path,manifest,backbone):
    k,m=map(read,(k_path,m_path))
    assert k["protocol"]==m["protocol"]==PROTOCOL and k["gpu"]==m["gpu"]
    assert k["manifest_sha256"]==m["manifest_sha256"]==digest(manifest)
    assert k["reference_sha256"]==m["reference_sha256"]
    base=json.loads(archive(backbone)[f"backbone-{SEEDS[0]}-0"])
    assert m["seed"]==SEEDS[0] and m["checkpoint_sha256"]==base["checkpoint_sha256"]
    assert len(k["lengths"])==len(set(k["lengths"]))==24 and len(m["widths"])==len(set(m["widths"]))==8
    expected={f"{n}-{a}" for n in k["lengths"] for a in MODES}
    assert set(k["warm"])==set(k["parity"])==expected
    assert all(all(row.values()) for row in k["parity"].values())
    assert set(m["outcomes"])=={f"{n}-{a}" for n in m["widths"] for a in MODES}
    assert all(x["logits_checked"]==4 for x in m["outcomes"].values())
    cold={}
    for engine in ENGINES:
        data=k["cold_wall_ms"][engine]
        assert set(data)==set(MODES)
        assert all(len(a)==24 and np.isfinite(a).all() and min(a)>0 for a in data.values())
        cold[engine]={"compilations":k["compiled_kernels"][engine],
            "total_seconds":sum(sum(values) for values in data.values())/1000,
            "first_invocation_p50_ms":{a:float(np.median(v)) for a,v in data.items()},
            "first_invocation_p95_ms":{a:float(np.quantile(v,.95)) for a,v in data.items()}}

    kernel={key:timing(x,15) for key,x in k["warm"].items()}
    model={key:timing(x["timings"],15) for key,x in m["outcomes"].items()}
    shift={}
    for name, measured in (("kernel",kernel),("model",model)):
        shift[name]={}
        for arm in MODES:
            values=[1-v["runtime-length"]["wall_p50_ms"]/v["fixed-length"]["wall_p50_ms"]
                    for shape,v in measured.items() if shape.endswith("-"+arm)]
            shift[name][arm]={key:float(f(values)) for key,f in (("median",np.median),("min",min),("max",max))}
    return {"protocol":PROTOCOL,"gpu":k["gpu"],"kernel_sha256":digest(k_path),"model_sha256":digest(m_path),
            "manifest_sha256":k["manifest_sha256"],"reference_sha256":k["reference_sha256"],
            "cold":cold,"cold_fraction_wall_saved":1-cold["runtime-length"]["total_seconds"]/cold["fixed-length"]["total_seconds"],
            "warm_kernel":kernel,"warm_model":model,"warm_speed_change":shift}


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    for k in ("kernels","model","manifest","backbone","output"):
        cli.add_argument(k,type=Path)
    a=cli.parse_args()
    write_json(a.output,summarize(a.kernels,a.model,a.manifest,a.backbone))
