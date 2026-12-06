"""Compare matched selector interventions by held host and paired seed."""
import argparse
import json
from pathlib import Path

import numpy as np

SEEDS=(220517,220531,220549)
ARMS=("full","backend_full","common","residual","sham_0","sham_1","sham_2","sham_3","shift")


def summarize(directory):
    records=[json.loads((directory/f"{seed}.json").read_text()) for seed in SEEDS]
    assert len({r["protocol"] for r in records})==len({r["seal"] for r in records})==1
    groups=sorted(records[0]["shots"]["full"])
    data={}
    for arm in ARMS:
        assert all(set(r["shots"][arm])==set(groups) for r in records)
        data[arm]=np.asarray([[r["shots"][arm][g] for g in groups] for r in records])
    ref=data["full"]
    n,miss=ref[...,0],ref[...,2]
    assert np.all(ref[...,4]==24*n)
    for a in data.values():
        np.testing.assert_array_equal(a[...,0],n)
        np.testing.assert_array_equal(a[...,2],miss)
    rng=np.random.default_rng(538083)
    boots=rng.multinomial(len(groups),np.full(len(groups),1/len(groups)),size=16000)
    seed_draws=rng.multinomial(len(SEEDS),np.full(len(SEEDS),1/len(SEEDS)),size=len(boots))
    diff={}
    total={}
    for name,a in data.items():
        total[name]=dict(coverage=float(a[...,1].sum()/n.sum()), novel=float(a[...,3].sum()/miss.sum()),
                shared_addresses=float(a[...,4].sum()/(24*n.sum())),
                near_ties=float(a[...,5].sum()/n.sum()), far_ties=float(a[...,6].sum()/n.sum()))
    sham=np.mean([data[a] for a in ARMS if a.startswith("sham_")],axis=0)
    for aa,bb,x,y in (("full","common",ref,data["common"]),
                      ("residual","full",data["residual"],ref),
                      ("residual","random_sham_mean",data["residual"],sham),
                      ("backend_full","full",data["backend_full"],ref)):
        diff[f"{aa}/{bb}"]={}
        for title,j,den in (("coverage",1,n),("novel",3,miss)):
            diff_raw=x[...,j]-y[...,j]
            num,denom=boots@diff_raw.T,boots@den.T
            diff[f"{aa}/{bb}"][title]=dict(mean=float(diff_raw.sum()/den.sum()),
                seed_means=(diff_raw.sum(1)/den.sum(1)).tolist(),
                group_ci=np.quantile(num.sum(1)/denom.sum(1),[.025,.975]).tolist(),
                group_seed_ci=np.quantile((num*seed_draws).sum(1)/(denom*seed_draws).sum(1),[.025,.975]).tolist())
    return dict(groups=len(groups),targets=int(n[0].sum()),lexical_misses=int(miss[0].sum()),
          means=total,comparisons=diff,fit_norms=[r["mean_norm"] for r in records],
          raw_seal=records[0]["seal"],protocol=records[0]["protocol"])


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("directory",type=Path)
    p.add_argument("out",type=Path)
    a=p.parse_args()
    a.out.write_text(json.dumps(summarize(a.directory),indent=2,sort_keys=True,allow_nan=False)+"\n")
