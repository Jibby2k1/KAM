"""Opened descriptive test of contextual separation at matched lexical depth and age."""
import argparse
import json
from pathlib import Path

import numpy as np

from probe import PANELS, numpy_data


def stats(panel, working, parent):
    joint=parent/"retained-joint"
    common=parent/"common-pretrained-identity"
    fit=panel=="dev"
    group_root=joint if fit else common
    seal=json.loads((group_root/("fit-source.json" if fit else "held-source.json")).read_text())
    tape=numpy_data(group_root/f"{panel}.npz",seal["domains"][panel]["sha256"])
    rc=json.loads((working/f"features-{panel}.json").read_text())
    d=numpy_data(working/f"features-{panel}.npz",rc["sha256"])
    w,t=d["row"],d["step"]
    mask=d["candidate"]
    second=tape["second"][w,t-1]
    label=tape["windows"][w,t+65]
    correct=(second==label[:,None])&mask
    wrong=(second!=label[:,None])&mask
    depth=tape["depth"][w,t-1]
    age_band=np.floor(np.log2(tape["age"][w,t-1].astype(np.float64).clip(1)))
    pairs=correct[:,:,None]&wrong[:,None,:]
    same=pairs&(depth[:,:,None]==depth[:,None,:])&(age_band[:,:,None]==age_band[:,None,:])
    out={}
    groups=tape["groups"][w]
    rng=np.random.default_rng(41286)
    for title,matched in [("all",pairs),("same_depth_same_octave",same)]:
        exists=matched.any((1,2))
        group_names=sorted(set(groups[exists]))
        x=d["keys"].astype(np.float64)
        z=d["sham"].astype(np.float64)
        stat=np.concatenate([x,z],axis=-1)
        # Weight queries equally. Within a query weight each eligible correct-wrong pair equally.
        dstat=((stat[:,:,None,:]-stat[:,None,:,:])*matched[...,None]).sum((1,2))
        delta=dstat[exists]/matched.sum((1,2))[exists,None]
        tgr=groups[exists]
        sums=np.asarray([delta[tgr==g].sum(0) for g in group_names])
        n=np.asarray([np.sum(tgr==g) for g in group_names])
        rs=rng.integers(len(n),size=(10000,len(n)))
        boot=sums[rs].sum(1)/n[rs].sum(1)[:,None]
        out[title]={"queries":int(exists.sum()),"groups":len(n),"pairs":int(matched.sum()),
                    "mean_keys":delta.mean(0)[:4].tolist(),"mean_edited":delta.mean(0)[4:].tolist(),
                    "keys_ci95":np.quantile(boot[:,:4],[.025,.975],axis=0).T.tolist()}
    return out


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("prior_root",type=Path)
    cli.add_argument("run",type=Path)
    args=cli.parse_args()
    r={p:stats(p,args.run,args.prior_root) for p in PANELS}
    (args.run/"margin-audit.json").write_text(json.dumps(r,indent=2,sort_keys=True)+"\n")
