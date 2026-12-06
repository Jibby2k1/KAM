"""Explore whether full context-depth geometry tracks frozen reader gains."""
import argparse
from pathlib import Path

import numpy as np

from score_distant import check, compute, estimate, read, sha, write


def run(work,out):
    source=read(work/"sources.json")
    specs=source["domains"]
    lock=read(work/"SCORE_LOCK.json")
    assert sha(work/"sources.json")==lock["source"]
    kinds=np.load(work/"token-classes.npy",allow_pickle=False)
    assert sha(work/"token-classes.npy")==source["classes"]
    models={}
    for mode in ("distil","neo"):
        docs={}
        features={}
        for key,meta in specs.items():
            raw=check(work/f"tape-{key}.npz",meta["sha256"])
            receipt=read(work/f"{mode}-{key}.json")
            assert receipt["tape"]==meta["sha256"] and receipt["lock"]==lock["capture"]
            a=check(work/f"{mode}-{key}.npz",receipt["sha256"])
            docs[key]=compute(raw,a,np.ones(meta["targets"]),kinds)
            outside=raw["full"][...,1]>128
            deep=np.where(outside,raw["full"][...,2],0).max(1)
            near=raw["local"][...,2].max(1)
            features[key]=(near,deep)
        cohorts={}
        for family in ("books","debates","all"):
            panel={k:v for k,v in docs.items() if family=="all" or specs[k]["family"]==family}
            table={}
            for depth in range(5):
                for local in ("zero","exists"):
                    name=f"far{depth}/{local}"
                    for key,row in panel.items():
                        nd,fd=features[key]
                        row["support"]["stratum"]=(fd==depth)&((nd==0) if local=="zero" else (nd>0))
                    table[name]=dict(
                        versus_local=estimate(panel,"full24","local24","stratum"),
                        versus_sham=estimate(panel,"full24","full_sham","stratum"),
                    )
            cohorts[family]=table
        models[mode]=cohorts
    write(out,dict(results=sha(work/"results.json"),scope="opened prescored panel; descriptive prefix-visible depth strata",models=models))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("work",type=Path)
    p.add_argument("out",type=Path)
    a=p.parse_args()
    run(a.work,a.out)
