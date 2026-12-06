"""Attribute the validation loss change to four support-overlap strata."""
import argparse
import json
from pathlib import Path

import numpy as np

SEEDS=(220517,220531,220549)
STRATA=("neither","baseline_only","centered_only","both")


def summarize(folder):
    r=[json.loads((folder/f"{s}.json").read_text()) for s in SEEDS]
    assert all(x["strata"]==list(STRATA) for x in r)
    assert len({x["seal"] for x in r})==len({x["protocol"] for x in r})==1
    groups=sorted(r[0]["roles"])
    assert len(groups)==128 and all(set(x["roles"])==set(groups) for x in r)
    data=np.array([[q["roles"][g] for g in groups] for q in r])
    n=data[...,0].sum(2)
    rng=np.random.default_rng(443890)
    draws=rng.multinomial(len(groups),np.full(len(groups),1/len(groups)),size=12000)
    seeds=rng.multinomial(len(SEEDS),np.full(len(SEEDS),1/len(SEEDS)),size=len(draws))
    boot_n=draws@n.T
    rows={}
    for i,key in enumerate(STRATA):
        a=data[:,:,i,:]
        x=a.sum((0,1))
        result=dict(fraction=x[0]/n.sum(),count_per_seed=a[...,0].sum(1).astype(int).tolist(),
                    mean_baseline_vote=x[4]/x[0],mean_centered_vote=x[5]/x[0],
                    true_decoder_prob=x[6]/x[0],mean_original_gate=x[7]/x[0],mean_new_gate=x[8]/x[0])
        for j,label in ((2,"loss"),(3,"fixed_gate_loss")):
            delta=a[...,j]-a[...,1]
            boot=draws@delta.T
            result[label]=dict(within_stratum=delta.sum()/x[0], contribution=delta.sum()/n.sum(),
                           source_seed_ci=np.quantile((boot*seeds).sum(1)/(boot_n*seeds).sum(1),[.025,.975]).tolist())
        rows[key]=result
    delta=(data[...,2]-data[...,1]).sum()/n.sum()
    assert abs(delta-sum(a["loss"]["contribution"] for a in rows.values()))<1e-12
    return dict(targets=int(n[0].sum()),groups=len(groups),strata=rows,loss_increase=float(delta))


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("receipt",type=Path)
    p.add_argument("out",type=Path)
    a=p.parse_args()
    a.out.write_text(json.dumps(summarize(a.receipt),indent=2,sort_keys=True,allow_nan=False)+"\n")
