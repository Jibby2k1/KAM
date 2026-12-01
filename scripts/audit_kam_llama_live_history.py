#!/usr/bin/env python3
"""Measure the causal contribution of live history inside the dot adapters."""

import argparse
from contextlib import contextmanager
from itertools import product
from pathlib import Path
from types import MethodType

import numpy as np

from audit_kam_natural_data import digest
from eval_kam_wikitext_full import DEVICE
from kam_adapter_preservation import SEEDS
from kam_math_kl_protocol import write_json
from prepare_kam_qasper_sufficiency import keyed,read

PROTOCOL="kam-ld06-llama-live-history-v1"
LIMITS={512:(1,8,32,128),4096:(1,32,256,1024)}


def freeze(work,parent,readers,holdout):
    phase=readers/"llama-layer-support-manifest.json"
    traces=parent/"llama-trajectory-manifest.json"
    natural=holdout/"support-ablation-manifest.json"
    body=holdout/"support-ablation-inputs.json"
    a,b,c=map(read,(phase,traces,natural))
    assert a["parent_sha256"]==digest(traces) and c["inputs_sha256"]==digest(body)
    fitted={}
    for seed,arm in product(SEEDS,("kam","dot")):
        p=parent/f"llama-trajectory-{seed}-{arm}.json"
        q=read(p)
        assert q["manifest_sha256"]==digest(traces)
        fitted[f"{seed}-{arm}"]={"receipt":digest(p),"pin":q["observation"]["points"]["256"]["snapshot_sha256"]}
    write_json(work/"llama-live-history-manifest.json",{"protocol":PROTOCOL,"source_sha256":digest(Path(__file__)),
               "trajectory":digest(traces),"test_512":digest(phase),"test_4096":digest(natural),
               "test_4096_inputs":digest(body),"fitted":fitted,"limits":LIMITS,
               "panel_counts":{"512":{k:len(v["positions"]) for k,v in a["test"].items()},
                              "4096":{k:len(v) for k,v in c["checks"].items()}}})


@contextmanager
def restrict(stack,window):
    import torch
    from torch.nn.functional import rms_norm,scaled_dot_product_attention
    from torch.nn.attention import SDPBackend,sdpa_kernel
    from kam_pretrained_adapters import HEADS,WIDTH

    original=[m.forward for m in stack.modules]
    def forward(mod,x):
        z=mod.down(rms_norm(x,(x.shape[-1],)))
        q,k,v=(p.unflatten(-1,(HEADS,WIDTH//HEADS)).transpose(1,2) for p in mod.qkv(z).chunk(3,dim=-1))
        t=torch.arange(x.size(1),device=x.device)
        delta=t[:,None]-t[None,:]
        permitted=(delta>=0)&(delta<window)
        with sdpa_kernel(SDPBackend.MATH):
            result=scaled_dot_product_attention(q,k,v,attn_mask=permitted)
        update=mod.up(mod.out(result.transpose(1,2).reshape_as(z)))
        return x+update.to(x.dtype)
    try:
        for m in stack.modules:
            assert m.arm=="dot" and m.mask is None and not m.cache_enabled
            m.forward=MethodType(forward,m)
        yield
    finally:
        for m,f in zip(stack.modules,original,strict=True):
            m.forward=f


def run(work,parent,readers,holdout,root,seed):
    import torch
    from torch.nn.attention import SDPBackend,sdpa_kernel
    from torch.nn.functional import cross_entropy
    from kam_pretrained_adapters import AdapterStack,mixed_precision
    from kam_adapter_preservation import load_registered_model,layers_for

    path=work/"llama-live-history-manifest.json"
    spec=read(path)
    assert spec["source_sha256"]==digest(Path(__file__)) and spec["protocol"]==PROTOCOL
    assert torch.cuda.get_device_name()==DEVICE
    a=read(readers/"llama-layer-support-manifest.json")
    assert spec["test_512"]==digest(readers/"llama-layer-support-manifest.json")
    assert spec["test_4096"]==digest(holdout/"support-ablation-manifest.json")
    assert spec["test_4096_inputs"]==digest(holdout/"support-ablation-inputs.json")
    assert spec["trajectory"]==digest(parent/"llama-trajectory-manifest.json")
    model,_=load_registered_model(root)
    pos={}
    for d,lock in a["test"].items():
        f=root/f"{d}-test.u32"
        assert digest(f)==lock["token_sha256"]
        stream=np.fromfile(f,dtype="<u4")
        pos[d]=[stream[p:p+513].astype(np.int64).tolist() for p in lock["positions"]]
    large=read(holdout/"support-ablation-inputs.json")
    meta=read(holdout/"support-ablation-manifest.json")
    assert all([(r["id"],keyed(r["tokens"])) for r in large[k]]==
               [(r["id"],r["digest"]) for r in meta["checks"][k]] for k in large)
    inputs={512:pos,4096:{d:[r["tokens"] for r in rows] for d,rows in large.items()}}
    raw={T:{d:torch.tensor(x,device="cuda") for d,x in cells.items()} for T,cells in inputs.items()}

    def score(widths=(512,4096)):
        table={}
        with torch.inference_mode(),mixed_precision(),sdpa_kernel(SDPBackend.FLASH_ATTENTION):
            for width in widths:
                sets=raw[width]
                values={}
                for domain,frames in sets.items():
                    nll=[]
                    target=128 if width==512 else 1024
                    piece=4 if width==512 else 1
                    for row in frames.split(piece):
                        hidden=model.model(input_ids=row[:,:-1],use_cache=False).last_hidden_state[:,-target:]
                        scores=[]
                        for h,y in zip(hidden.split(128,dim=1),row[:,-target:].split(128,dim=1),strict=True):
                            logits=model.lm_head(h).float()
                            n=cross_entropy(logits.flatten(0,1),y.reshape(-1),reduction="none")
                            scores.append(n.view(len(row),-1))
                        nll.extend(torch.cat(scores,dim=1).double().mean(dim=1).tolist())
                    values[domain]=nll
                table[str(width)]=values
        return table

    results={}
    for arm in ("kam","dot"):
        label=f"{seed}-{arm}"
        lock=spec["fitted"][label]
        assert digest(parent/f"llama-trajectory-{label}.json")==lock["receipt"]
        file=parent/f"{label}/snapshots/256.pt"
        assert digest(file)==lock["pin"]
        stack=AdapterStack(model,arm,seed=seed,layers=layers_for(model))
        stack.modules.load_state_dict(torch.load(file,map_location="cpu",weights_only=True)["adapter"])
        stack.context(None,False)
        results[f"{arm}-native"]=score()
        if arm=="dot":
            # Keep the mask backend fixed between the unlimited attention and all shorter windows.
            for n in (4096,1,8,32,128,256,1024):
                widths=tuple(w for w,limits in LIMITS.items() if n==4096 or n in limits)
                with restrict(stack,n):
                    results[str(n)]=score(widths)
            assert score()==results["dot-native"]
        stack.close()
    write_json(work/f"llama-live-history-{seed}.json",{"protocol":PROTOCOL,"source_sha256":spec["source_sha256"],
               "manifest_sha256":digest(path),"seed":seed,"gpu":DEVICE,"torch":str(torch.__version__),
               "measurements":results})


def summary(work,out):
    manifest=work/"llama-live-history-manifest.json"
    spec=read(manifest)
    assert spec["source_sha256"]==digest(Path(__file__)) and spec["protocol"]==PROTOCOL
    files={manifest.stem:digest(manifest)}
    raw=[]
    for s in SEEDS:
        f=work/f"llama-live-history-{s}.json"
        r=read(f)
        assert r["seed"]==s and r["manifest_sha256"]==digest(manifest)
        assert r["source_sha256"]==spec["source_sha256"] and r["protocol"]==PROTOCOL
        raw.append(r["measurements"])
        files[f.stem]=digest(f)
    rng=np.random.default_rng(574022)
    table={}
    for w,n in spec["panel_counts"].items():
        cells={}
        for domain,count in n.items():
            draws=rng.integers(count,size=(10000,count))
            def stack(k):
                d=np.asarray([r[k][w][domain] for r in raw])
                assert d.shape==(3,count)
                return d
            def estimate(d):
                assert np.isfinite(d).all()
                return {"mean":float(d.mean()),"seeds":d.mean(axis=1).tolist(),
                        "paired95":np.quantile(d.mean(axis=0)[draws].mean(axis=1),(.025,.975)).tolist()}
            a,k,full=(stack(z) for z in ("dot-native","kam-native","4096"))
            gap=k-full
            modes={}
            for limit in spec["limits"][w]:
                x=stack(str(limit))
                modes[str(limit)]={"dot_ppl":float(np.exp(x.mean())), "delta_from_math_full":estimate(x-full),
                                  "remaining_kam_minus_dot":estimate(k-x),
                                  "fraction_of_reference_gap":float((x-full).mean()/gap.mean()) if gap.mean()!=0 else None}
            cells[domain]={"native_ppl":{"kam":float(np.exp(k.mean())),"dot":float(np.exp(a.mean()))},
                           "native_gap":estimate(k-a),"math_reference_gap":estimate(gap),
                           "math_vs_native_abs_window_average":float(np.abs(a-full).mean()),
                           "windowed":modes}
        table[w]=cells
    gate=all(table["512"][k]["math_vs_native_abs_window_average"]<=.02 and
             table["512"][k]["math_reference_gap"]["mean"]>=.02 and
             table["512"][k]["windowed"]["32"]["fraction_of_reference_gap"]>=.5 and
             table["512"][k]["windowed"]["32"]["delta_from_math_full"]["paired95"][0]>0
             for k in ("wiki","code"))
    write_json(out,{"protocol":PROTOCOL,"raw_sha256":files,"primary_gate":gate,"results":table})


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("phase",choices=("freeze","run","summary"))
    p.add_argument("work",type=Path)
    p.add_argument("target",type=Path)
    p.add_argument("--parent",type=Path)
    p.add_argument("--holdout",type=Path)
    p.add_argument("--original",type=Path)
    p.add_argument("--seed",type=int,choices=SEEDS)
    a=p.parse_args()
    if a.phase=="freeze":
        freeze(a.work,a.parent,a.target,a.holdout)
    elif a.phase=="run":
        run(a.work,a.parent,a.target,a.holdout,a.original,a.seed)
    else:
        summary(a.work,a.target)
