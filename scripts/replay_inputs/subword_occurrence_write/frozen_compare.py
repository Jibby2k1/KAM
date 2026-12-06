"""Compare one frozen language model with the same sealed memory reads."""
import argparse
import json
from pathlib import Path
import numpy as np
from scipy.optimize import minimize_scalar
import torch

from occurrence import Counts, DOMAINS, SEEDS, Write, frame, load, losses, predict, weights
from prepare import sha, write


def verified(root,name):
    head=json.loads((root/f"frozen-{name}.json").read_text())
    path=root/f"frozen-{name}.npz"
    if sha(path)!=head["predictions_sha256"] or sha(root/f"{name}.npz")!=head["held_sha256"]:
        raise ValueError("frozen predictions differ from recorded source")
    return np.exp(np.load(path)["log_probs"].astype(np.float64))


def combine(root):
    manifest=json.loads((root/"fit-seal.json").read_text())
    if any(sha(root/k)!=v for k,v in manifest["files"].items()):
        raise ValueError("write fits no longer sealed")
    counts=Counts(load(root,"count-train"))
    cfg=json.loads((root/f"fit-{SEEDS[0]}.json").read_text())["baseline"]
    de=frame(load(root,"dev"),counts)
    p=verified(root,"dev")
    cache=(weights(de["x"]@cfg["clause"],de["p"])*de["y"]).sum(axis=-1)
    def score(w):
        return -np.log(predict(p,cache,de["p"],w)).mean()
    optimum=minimize_scalar(score,bounds=(0,.8),method="bounded",options={"xatol":1e-11})
    g=min((0.,.8,float(optimum.x)),key=score)
    results={}
    for name in DOMAINS:
        d=load(root,name)
        f=frame(d,counts)
        b=verified(root,name)
        offset=f["x"]@cfg["clause"]
        fixed_weights=weights(offset,f["p"])
        c=(fixed_weights*f["y"]).sum(axis=-1)
        lexical=(weights(f["x"][...,:2]@cfg["lexical"],f["p"])*f["y"]).sum(axis=-1)
        shifted=d["value"].copy()
        for i in np.flatnonzero((f["age"]>128).sum(axis=-1)>1):
            for depth in range(1,5):
                j=np.flatnonzero((f["age"][i]>128)&(f["depth"][i]==depth))
                if len(j)>1:
                    shifted[i,j]=np.roll(shifted[i,j],1+i%(len(j)-1))
        sham_cache=(fixed_weights*(shifted==f["target"][:,None])).sum(axis=-1)
        fixed=-np.log(predict(b,c,f["p"],g))
        baseline=-np.log(b)
        f["b"]=b
        arms={"frozen":baseline,"clause":fixed,
              "lexical":-np.log(predict(b,lexical,f["p"],g)),
              "far_value_sham":-np.log(predict(b,sham_cache,f["p"],g)),
              "marginal":-np.log(predict(b,counts.mass[f["target"]],f["p"],g))}
        seeds={a:[] for a in ("static","occurrence")}
        for seed in SEEDS:
            for arm in seeds:
                m=Write()
                m.load_state_dict(torch.load(root/f"seed-{seed}/{arm}.pt",weights_only=True,map_location="cpu"))
                seeds[arm].append(losses(m,f,offset,g,f["prototype"] if arm=="static" else f["k"]))
        arms.update({a:np.mean(v,axis=0) for a,v in seeds.items()})
        units,ix=np.unique(f["group"],return_inverse=True)
        totals=np.bincount(ix)
        samples=np.random.default_rng(53154).integers(0,len(totals),(5000,len(totals)))
        result={"tokens":len(b),"chapters":len(units),"nll":{a:float(v.mean()) for a,v in arms.items()},"gain_vs_frozen":{}}
        for a,v in arms.items():
            d=np.bincount(ix,weights=baseline-v)
            dist=d[samples].sum(axis=1)/totals[samples].sum(axis=1)
            result["gain_vs_frozen"][a]={"gain":float(d.sum()/totals.sum()),"ci95":np.quantile(dist,[.025,.975]).tolist()}
        result["relative_to_clause"]={}
        for a in arms:
            if a=="clause":
                continue
            d=np.bincount(ix,weights=fixed-arms[a])
            dist=d[samples].sum(axis=1)/totals[samples].sum(axis=1)
            result["relative_to_clause"][a]={"gain":float(d.sum()/totals.sum()),"ci95":np.quantile(dist,[.025,.975]).tolist()}
        results[name]=result
    write(root/"frozen-summary.json",{"dev_calibrated_memory_weight":g,
                                    "held":results,"protocol_fit_seal":sha(root/"fit-seal.json")})


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    a=p.parse_args()
    torch.set_num_threads(1)
    combine(a.root)
