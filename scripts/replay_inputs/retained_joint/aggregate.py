"""Resample source units with the same paired seeds and summarize frozen interventions."""
import argparse
import json
from pathlib import Path

import numpy as np

from train import ARMS, HELD, SEEDS, sha, write

CONTRASTS = {
    "identity_over_independent": ("retained", "independent"),
    "identity_over_fresh": ("retained", "fresh"),
    "fresh_over_plain": ("fresh", "plain"),
    "frozen_identity": ("retained", "frozen_independent"),
    "fit_difference_under_independence": ("frozen_independent", "independent"),
    "frozen_extension": ("retained", "frozen_fresh"),
}


def unit_columns(data, key_new, key_ref, subgroup):
    delta = np.stack([x[key_ref].astype(np.float64)-x[key_new] for x in data])
    if subgroup != "all":
        masks = np.stack([x[f"frozen_{subgroup}"] for x in data])
        if not np.all(masks == masks[0]):
            raise ValueError(f"record membership changed by a seed: {subgroup}")
        selected=masks[0]
    else:
        selected=np.ones(delta.shape[1],dtype=bool)
    group=data[0]["groups"]
    labels, inverse=np.unique(group[selected],return_inverse=True)
    sizes=np.bincount(inverse)
    totals=np.stack([np.bincount(inverse,weights=d[selected]) for d in delta]) if len(labels) else np.empty((len(data),0))
    return sizes, totals


def paired(columns):
    rng=np.random.default_rng(468073)
    sizes=np.concatenate([n for n,_ in columns])
    if not len(sizes):
        return {"targets":0,"groups":0}
    totals=np.concatenate([t for _,t in columns],axis=1)
    numerators=np.zeros(6000)
    denominators=np.zeros(6000)
    for n,t in columns:
        if len(n):
            indices=rng.integers(0,len(n),size=(6000,len(n)))
            numerators+=t.mean(0)[indices].sum(1)
            denominators+=n[indices].sum(1)
    point=totals.sum(1)/sizes.sum()
    return {"gain":float(point.mean()), "by_seed":point.tolist(),
            "ci95":np.quantile(numerators/denominators,[.025,.975]).tolist(),
            "targets":int(sizes.sum()),"groups":int(len(sizes))}


def evaluate(members):
    contrast={}
    for name,(new,ref) in CONTRASTS.items():
        contrast[name]={k:paired([unit_columns(data,new,ref,k) for data in members])
                        for k in ("all","support","joint_correct","different_record_only")}
    losses={k:np.asarray([np.concatenate([d[i][k] for d in members]).mean(dtype=np.float64)
                          for i in range(len(SEEDS))]) for k in ARMS}
    geometry={}
    for i,seed in enumerate(SEEDS):
        data={k:np.concatenate([d[i][f"frozen_{k}"] for d in members])
              for k in ("posterior","support","branch_gate","record_kl")}
        support=data["support"]
        geometry[str(seed)]={"support_fraction":float(support.mean()),
                             "mean_gate":float(data["branch_gate"].mean()),
                             "record_kl":float(data["record_kl"][support].mean()),
                             "posterior_quantiles":np.quantile(data["posterior"][support],[.1,.5,.9]).tolist()}
    return {"nll":{k:v.tolist() for k,v in losses.items()},
            "perplexity":{k:float(np.exp(v.mean())) for k,v in losses.items()},
            "geometry":geometry,"contrasts":contrast}


def aggregate(root):
    source=sha(root/"held-source.json")
    seals={str(s):sha(root/f"seed-{s}/seal.json") for s in SEEDS}
    all_results={name:[] for name in HELD}
    for seed in SEEDS:
        prefix=root/f"seed-{seed}"
        receipt=json.loads((prefix/"held.json").read_text())
        if receipt["seals"]!=seals or receipt["held_source"]!=source:
            raise ValueError("held receipt points to changed selection or data")
        for name in HELD:
            path=prefix/f"held-{name}.npz"
            if sha(path)!=receipt["domains"][name]["sha256"]:
                raise ValueError("held output changed")
            with np.load(path) as f:
                data=dict(f)
            if len(data["groups"])!=receipt["domains"][name]["targets"]:
                raise ValueError("held denominator changed")
            if all_results[name]:
                np.testing.assert_array_equal(data["groups"],all_results[name][0]["groups"])
            all_results[name].append(data)
    result={name:evaluate([data]) for name,data in all_results.items()}
    result["books"]=evaluate([all_results[n] for n in ("jerome","collins","gaskell")])
    points=[result[n]["contrasts"]["identity_over_independent"]["all"] for n in ("2022","2023","books")]
    passed=all(r["gain"]>=.001 and r["ci95"][0]>0 and min(r["by_seed"])>0 for r in points)
    write(root/"summary.json",{"domains":result,"advance":passed,"held_source":source,"fit_seals":seals})


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    aggregate(parser.parse_args().root)
