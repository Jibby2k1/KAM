"""Aggregate the matched checkpoint outputs with paired document resampling."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

SEEDS = (710831, 710839, 710857)
MODES = ("mean", "recent", "control", "detached")
COHORTS = ("wikitext", "wiki", "gutenberg", "fedreg", "fresh_book", "fresh_fr")


def load(path):
    return json.loads(path.read_text())


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def group_mean(numerator, count, boot):
    keep = count[:, boot].sum((0,2)) > 0
    if not np.any(keep):
        return None
    boot = boot[keep]
    scores = numerator[:,boot].sum((0,2)) / count[:,boot].sum((0,2))
    return dict(mean=float(numerator.sum()/count.sum()),
                ci=np.quantile(scores,[.025,.975]).tolist(),
                per_seed=(numerator.sum(1)/count.sum(1)).tolist(),
                targets=int(count[0].sum()))


def aggregate(cohort, held):
    sample = held[(SEEDS[0], "mean")][cohort]
    strata, metrics = sample["strata"], sample["metrics"]
    ids = tuple(sample["groups"])
    boot=np.random.default_rng(700433).integers(len(ids),size=(20000,len(ids)))
    a={}
    for m in MODES:
        l=[]
        for seed in SEEDS:
            r=held[(seed,m)][cohort]
            assert tuple(r["groups"])==ids and r["strata"]==strata and r["metrics"]==metrics
            l.append([r["groups"][i] for i in ids])
        a[m]=np.asarray(l)
    n=a["mean"][...,0]
    assert all(np.array_equal(v[...,0],n) for v in a.values())
    i=metrics.index("loss")
    base={m:group_mean(x[:,:,0,i],n[:,:,0],boot) for m,x in a.items()}
    paired = {}
    for m,r in (("recent","mean"),("recent","control"),("recent","detached"),("control","mean"),("detached","mean")):
        d=a[r][...,i]-a[m][...,i]
        paired[f"{m}_over_{r}"]={label:group_mean(d[:,:,j],n[:,:,j],boot) for j,label in enumerate(strata)}
    edit_fields={}
    e=a["recent"][:,:,strata.index("paired_edit"),:]
    for label in ("removed","sham","restored","dose"):
        edit_fields[label]=group_mean(e[:,:,metrics.index(label)],e[:,:,0],boot)
    counter={}
    for m in MODES:
        cf=np.array([[held[(seed,m)][cohort]["context_counterfactual"][i] for i in ids] for seed in SEEDS])
        np.testing.assert_array_equal(cf[:,:,0],n[:,:,0])
        counter[m]={label:group_mean(cf[:,:,index],cf[:,:,denom],boot)
                    for label,index,denom in (("sham_source_prefix",1,0),("zero_source_term",2,0),
                                             ("vote_tv",3,0),("prefix_sham_eligible",4,0),
                                             ("cosine_mse",5,6),("reverse_lag",7,0))}
    assert counter["mean"]["reverse_lag"]["mean"]==0
    return dict(documents=len(ids),targets=int(n[0,:,0].sum()),nll=base,
             byte_perplexity={m:float(np.exp(z["mean"])) for m,z in base.items()},
             paired=paired,context=counter,causal_value=edit_fields)


def summarize(root):
    seal=root/"QUALIFIED.json"
    lock=load(seal)
    fitted={}
    held={}
    for seed in SEEDS:
        for mode in MODES:
            path=root/f"fit-{seed}-{mode}.json"
            assert sha(path)==lock["fit"][path.name]
            fit=load(path)
            result=load(root/f"held-{seed}-{mode}.json")
            assert result["seal"]==sha(seal) and result["fit"]==sha(path)
            assert result["seed"]==seed and result["mode"]==mode
            fitted[f"{seed}/{mode}"]=dict(parameters=fit["parameters"],gpu=fit["gpu"],
                trace={k:dict(dev_nll=v["dev"]["nll"],train_nll=v["train_nll_since_last"],
                       source_weight=v["source_weight"],targets=v["targets"],
                       measured_optimizer_seconds=v["measured_optimizer_seconds"])
                    for k,v in fit["trace"].items()})
            held[(seed,mode)]=result["scores"]
    cohorts={k:aggregate(k,held) for k in COHORTS}
    flags={}
    for k,v in cohorts.items():
        flags[k]={}
        for comparison in ("recent_over_mean","recent_over_control"):
            row=v["paired"][comparison]["all"]
            flags[k][comparison]=bool(row["mean"]>=.002 and row["ci"][0]>0 and sum(x>0 for x in row["per_seed"])>=2)
        flags[k]["advance"]=all(flags[k].values())
    return dict(seal=sha(seal),cohorts=cohorts,fit=fitted,commission=flags)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root",type=Path)
    parser.add_argument("out",type=Path)
    args=parser.parse_args()
    args.out.write_text(json.dumps(summarize(args.root),indent=2,sort_keys=True,allow_nan=False)+"\n")
