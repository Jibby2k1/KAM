#!/usr/bin/env python3
"""Test layer-specific routed values against frozen domain and pooled mean reads."""

import argparse
from contextlib import contextmanager
from itertools import product
from pathlib import Path

import numpy as np

from audit_kam_llama_learning_dynamics import CONTEXT,DATASETS,TARGET
from eval_kam_wikitext_full import DEVICE
from kam_adapter_preservation import SEEDS
from kam_math_kl_protocol import write_json
from prepare_kam_qasper_sufficiency import read
from audit_kam_natural_data import digest

PROTOCOL="kam-ld06-llama-support-layer-causality-v1"
MODES=("reassign","domain-mean","pooled-mean")
TEST_N=24
SHIFT=97


def freeze(work,parent,original):
    source=parent/"llama-trajectory-manifest.json"
    spec=read(source)
    rng=np.random.default_rng(572611)
    frames={}
    pins={}
    for k in DATASETS:
        previous=spec["test_geometries"]["test"][k]
        f=original/f"{k}-test.u32"
        assert digest(f)==previous["token_sha256"]
        width=f.stat().st_size//4
        allowed=[i for i in range(32768,width-(CONTEXT+1),1024) if i not in previous["positions"]]
        frames[k]={"positions":sorted(rng.choice(allowed,size=TEST_N,replace=False).tolist()),
                   "token_sha256":digest(f)}
    for seed in SEEDS:
        p=parent/f"llama-trajectory-{seed}-kam.json"
        q=read(p)
        assert q["manifest_sha256"]==digest(source)
        pins[str(seed)]={"receipt":digest(p),"checkpoint":q["observation"]["points"]["256"]["snapshot_sha256"]}
    write_json(work/"llama-layer-support-manifest.json",{"protocol":PROTOCOL,"source_sha256":digest(Path(__file__)),
               "parent_sha256":digest(source),"test":frames,"checkpoint_lock":pins,
               "shift":SHIFT,"test_windows":TEST_N,"context":CONTEXT,"targets":TARGET})


@contextmanager
def edit(module, replacement):
    import torch

    values=module.experts.values
    before=values.detach().clone()
    try:
        with torch.no_grad():
            values.copy_(replacement)
        yield
    finally:
        with torch.no_grad():
            values.copy_(before)


def run(work,parent,root,seed):
    import torch
    from kam_adapter_preservation import load_registered_model,layers_for
    from kam_pretrained_adapters import AdapterStack,mixed_precision
    from torch.nn.functional import cross_entropy

    assert torch.cuda.get_device_name()==DEVICE
    path=work/"llama-layer-support-manifest.json"
    spec=read(path)
    prior=parent/"llama-trajectory-manifest.json"
    assert spec["source_sha256"]==digest(Path(__file__)) and spec["parent_sha256"]==digest(prior)
    previous=parent/f"llama-trajectory-{seed}-kam.json"
    pin=spec["checkpoint_lock"][str(seed)]
    assert pin["receipt"]==digest(previous)
    snapshot=parent/f"{seed}-kam/snapshots/256.pt"
    assert digest(snapshot)==pin["checkpoint"]
    state=torch.load(snapshot,map_location="cpu",weights_only=True)
    model,_=load_registered_model(root)
    stack=AdapterStack(model,"kam",seed=seed,layers=layers_for(model))
    stack.modules.load_state_dict(state["adapter"])
    contributions=read(previous)["probes"]["256"]["validation"]
    raw=np.stack([contributions[k]["weight_mass"] for k in DATASETS])
    assert raw.shape==(3,4,256)
    normalized=raw/raw.sum(axis=-1,keepdims=True)
    test={}
    for k in DATASETS:
        tokenfile=root/f"{k}-test.u32"
        locked=spec["test"][k]
        assert digest(tokenfile)==locked["token_sha256"]
        tape=np.fromfile(tokenfile,dtype="<u4")
        array=np.stack([tape[p:p+CONTEXT+1] for p in locked["positions"]]).astype(np.int64)
        test[k]=torch.as_tensor(array,device="cuda")
        assert tuple(test[k].shape)==(TEST_N,CONTEXT+1)

    def nll(domain):
        seq=test[domain]
        figures=[]
        with torch.inference_mode(),mixed_precision():
            stack.context(None,False)
            for item in seq.split(4):
                hidden=model.model(input_ids=item[:,:-1],use_cache=False).last_hidden_state[:,-TARGET:]
                logits=model.lm_head(hidden).float()
                loss=cross_entropy(logits.flatten(0,1),item[:,-TARGET:].reshape(-1),reduction="none")
                figures.extend(loss.view(-1,TARGET).mean(-1).tolist())
        return figures

    native={k:nll(k) for k in DATASETS}
    result={}
    for i,module in enumerate(stack.modules):
        stage={}
        bank=module.experts.values.detach()
        weight=torch.as_tensor(normalized[:,i],device="cuda",dtype=torch.float32)
        average=weight@bank
        permuted=bank.roll(SHIFT,dims=0)
        pooled=average.mean(dim=0).expand_as(bank)
        for j,k in enumerate(DATASETS):
            replacements={"reassign":permuted,"domain-mean":average[j].expand_as(bank),"pooled-mean":pooled}
            changes={}
            for mode in MODES:
                with edit(module,replacements[mode]):
                    changes[mode]=nll(k)
            stage[k]=changes
        result[str(i)]=stage
    assert all(nll(k)==native[k] for k in DATASETS)
    stack.close()
    write_json(work/f"llama-layer-support-{seed}.json",{"protocol":PROTOCOL,"source_sha256":spec["source_sha256"],
               "manifest_sha256":digest(path),"seed":seed,"gpu":DEVICE,"torch":str(torch.__version__),
               "checkpoint_sha256":pin["checkpoint"],"reference":native,"interventions":result})


def summary(work,output):
    manifest=work/"llama-layer-support-manifest.json"
    spec=read(manifest)
    assert spec["source_sha256"]==digest(Path(__file__)) and spec["protocol"]==PROTOCOL
    signed={manifest.stem:digest(manifest)}
    runs=[]
    for seed in SEEDS:
        path=work/f"llama-layer-support-{seed}.json"
        r=read(path)
        assert r["seed"]==seed and r["manifest_sha256"]==digest(manifest)
        assert r["source_sha256"]==spec["source_sha256"] and r["checkpoint_sha256"]==spec["checkpoint_lock"][str(seed)]["checkpoint"]
        assert r["protocol"]==PROTOCOL
        runs.append(r)
        signed[path.stem]=digest(path)
    samples=np.random.default_rng(572611).integers(TEST_N,size=(10000,TEST_N))

    def contrast(x):
        assert x.shape==(3,TEST_N) and np.isfinite(x).all()
        return {"mean_nats":float(x.mean()),"by_seed":x.mean(axis=1).tolist(),
                "paired95":np.quantile(x.mean(axis=0)[samples].mean(axis=1),(.025,.975)).tolist()}

    report={}
    for i,d in product(map(str,range(4)),DATASETS):
        a=np.stack([r["reference"][d] for r in runs])
        modes={m:np.stack([r["interventions"][i][d][m] for r in runs]) for m in MODES}
        effects={m:contrast(modes[m]-a) for m in modes}
        effects["pooled_minus_domain_mean"]=contrast(modes["pooled-mean"]-modes["domain-mean"])
        report.setdefault(i,{})[d]={"native_ppl":float(np.exp(a.mean())),"effects":effects}
    check=[]
    for k in ("wiki","code"):
        cell=report["3"][k]["effects"]["reassign"]
        check.append(cell["mean_nats"]>=.02 and cell["paired95"][0]>0)
    write_json(output,{"protocol":PROTOCOL,"raw_sha256":signed,"test_windows_per_domain":TEST_N,
                       "last_layer_assignment_gate":all(check),"results":report})


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("phase",choices=("freeze","run","summary"))
    p.add_argument("work",type=Path)
    p.add_argument("parent",type=Path)
    p.add_argument("--original",type=Path)
    p.add_argument("--seed",type=int,choices=SEEDS)
    a=p.parse_args()
    if a.phase=="freeze":
        assert a.original
        freeze(a.work,a.parent,a.original)
    elif a.phase=="run":
        assert a.original and a.seed in SEEDS
        run(a.work,a.parent,a.original,a.seed)
    else:
        summary(a.work,a.parent)
