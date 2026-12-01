#!/usr/bin/env python3
"""Summarize native residual adapter gradients, routing weights and paired loss."""

import argparse
from itertools import product
from pathlib import Path

import numpy as np

from audit_kam_llama_learning_dynamics import AGES,ARMS,DATASETS,PREMISES,PROBES,PROTOCOL,digest
from kam_adapter_preservation import SEEDS
from kam_math_kl_protocol import write_json
from prepare_kam_qasper_sufficiency import read


def effective(values):
    use=values[values>0]
    p=use/use.sum()
    return float(np.exp(-(p*np.log(p)).sum()))


def divergence(distribution):
    p=distribution/distribution.sum(axis=-1,keepdims=True)
    center=p.mean(axis=0)
    observed=p>0
    relative=np.zeros_like(p)
    relative[observed]=p[observed]*np.log(p[observed]/np.broadcast_to(center,p.shape)[observed])
    return float(relative.sum(axis=-1).mean()/np.log(2))


def summarize(work,output):
    lock=work/"llama-trajectory-manifest.json"
    spec=read(lock)
    assert spec["protocol"]==PROTOCOL
    paths={lock.stem:digest(lock)}
    runs={}
    for seed,arm in product(SEEDS,ARMS):
        lab=f"{seed}-{arm}"
        f=work/f"llama-trajectory-{lab}.json"
        r=read(f)
        assert r["protocol"]==PROTOCOL and r["manifest_sha256"]==digest(lock)
        assert r["source_sha256"]==spec["source_sha256"] and (r["seed"],r["arm"])==(seed,arm)
        assert set(map(int,r["probes"]))==set(AGES)
        assert {k:r["fit"][k] for k in PREMISES}==spec["locked_originals"][lab]["exposure"]
        for step in ("0","256"):
            assert set(r["probes"][step]["sealed_test"])==set(DATASETS)
        assert all("sealed_test" not in r["probes"][str(age)] for age in AGES[1:-1])
        runs[lab]=r
        paths[f.stem]=digest(f)
    assert len({(r["gpu"],r["torch"]) for r in runs.values()})==1
    test={}
    draw=np.random.default_rng(572114).integers(PROBES,size=(10000,PROBES))
    for d in DATASETS:
        report={}
        for s in ("0","256"):
            y={arm:np.stack([runs[f"{seed}-{arm}"]["probes"][s]["sealed_test"][d]["nll"] for seed in SEEDS])
               for arm in ARMS}
            assert all(x.shape==(3,PROBES) and np.isfinite(x).all() for x in y.values())
            dif=(y["kam"]-y["dot"])
            report[s]={"means":{arm:float(x.mean()) for arm,x in y.items()},
                       "paired_nll":float(dif.mean()),"per_seed":dif.mean(axis=1).tolist(),
                       "paired95":np.quantile(dif.mean(axis=0)[draw].mean(axis=1),(.025,.975)).tolist()}
        test[d]=report
    routes={}
    profiles={}
    for seed in SEEDS:
        a=runs[f"{seed}-kam"]
        b=runs[f"{seed}-dot"]
        assert a["fit"]["exposure_sha256"]==b["fit"]["exposure_sha256"]
        phases={}
        for s in map(str,AGES):
            x=a["observation"]["points"][s]
            y=a["probes"][s]["validation"]
            weights=np.stack([y[k]["weight_mass"] for k in DATASETS])
            assert weights.shape==(3,4,256)
            layers=[{"route_domain_js_bits":divergence(weights[:,i]),
                     "weight_effective":{k:effective(weights[g,i]) for g,k in enumerate(DATASETS)},
                     "nonzero_gradient_rows":x["grads"].get(str(i),{}).get("experts.values",{}).get("value_rows_nonzero_grad"),
                     "rows_with_adam_first_moment":x["parameters"][str(i)]["experts.values"]["value_rows_with_momentum"],
                     "projection_grad_l2":x["grads"].get(str(i),{}).get("up.weight",{}).get("gradient_l2"),
                     "projection_norm":x["parameters"][str(i)]["up.weight"]["parameter_l2"],
                     "residual_relative_norm":{k:y[k]["residual_ratio"][i] for k in DATASETS}}
                    for i in range(4)]
            phases[s]=layers
        for m in (a,b):
            probe=m["observation"]["points"]["1"]["grads"]
            assert all(layer["up.weight"]["gradient_l2"]>0 and layer["down.weight"]["gradient_l2"]==0
                       for layer in probe.values())
            assert all(others["gradient_l2"]==0 for layer in probe.values() for k,others in layer.items() if k!="up.weight")
            arm=m["arm"]
            profiles[f"{seed}-{arm}"]={"recording_seconds":m["observation"]["observer_seconds"],
                  "elapsed_s_with_instrumentation":m["fit"]["training"][-1]["elapsed_s"],
                  "peak_training_bytes":m["fit"]["peak_gpu_bytes"],
                  "validation_nll":{d:[float(np.mean(m["probes"][str(age)]["validation"][d]["nll"])) for age in AGES]
                                    for d in DATASETS}}
        assert all(q["nonzero_gradient_rows"]==0 for q in phases["1"])
        assert all(q["nonzero_gradient_rows"]>0 for q in phases["2"])
        routes[str(seed)]=phases
    write_json(output,{"protocol":PROTOCOL,"raw_sha256":paths,"early_path_check":True,"ages":AGES,"test":test,
                       "paired_runs":profiles,"fixed_bank_trajectories":routes})


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("work",type=Path)
    p.add_argument("output",type=Path)
    a=p.parse_args()
    summarize(a.work,a.output)
