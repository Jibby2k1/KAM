"""Partition gain without confusing label support with useful probability."""
import argparse
from pathlib import Path

import numpy as np

from score_distant import G, check, compute, read, sha, write


def run(work,out):
    source=read(work/"sources.json")
    lock=read(work/"SCORE_LOCK.json")
    assert sha(work/"sources.json")==lock["source"]
    assert sha(work/"score_distant.py")==lock["score"]
    classes=np.load(work/"token-classes.npy",allow_pickle=False)
    assert sha(work/"token-classes.npy")==source["classes"]
    count=check(work/"count-held.npz",read(work/"COUNT_HELD.json")["sha256"])
    model_report={}
    for model in ("distil","neo"):
        docs={}
        for key,spec in source["domains"].items():
            tape=check(work/f"tape-{key}.npz",spec["sha256"])
            receipt=read(work/f"{model}-{key}.json")
            assert receipt["lock"]==lock["capture"] and receipt["tape"]==spec["sha256"]
            data=check(work/f"{model}-{key}.npz",receipt["sha256"])
            rows=compute(tape,data,count[key],classes)
            p=rows["probabilities"]
            s=rows["support"]
            local,full=s["local"],s["full"]
            partitions={"gained_support":full&~local,"lost_support":local&~full,
                        "both_supported":local&full,"neither_supported":~(local|full)}
            assert sum(v.sum() for v in partitions.values())==len(local)
            active=(tape["full"][...,2]>0).any(1)
            gap=np.log(p["full24"]/p["local24"])
            delta=np.log(p["full24"]/p["native128"])
            np.testing.assert_allclose(delta[active&~full],np.log1p(-G),rtol=0,atol=1e-15)
            np.testing.assert_array_equal(delta[~active],np.zeros((~active).sum()))
            docs[key]=dict(targets=len(local),parts={k:[int(v.sum()),float(gap[v].sum())] for k,v in partitions.items()},
                           active_misses=int((active&~full).sum()),
                           active_miss_contribution=float(delta[active&~full].sum()),
                           supported_contribution=float(delta[full].sum()))
        for genre in ("debates","books","all"):
            group=[v for k,v in docs.items() if genre=="all" or source["domains"][k]["family"]==genre]
            n=sum(x["targets"] for x in group)
            keys=group[0]["parts"]
            model_report.setdefault(model,{})[genre]=dict(targets=n,
                partitions={k:dict(count=sum(v["parts"][k][0] for v in group),
                    gain_per_target=sum(v["parts"][k][1] for v in group)/n) for k in keys},
                active_misses=sum(v["active_misses"] for v in group),
                active_miss_contribution=sum(v["active_miss_contribution"] for v in group)/n,
                supported_contribution=sum(v["supported_contribution"] for v in group)/n)
    write(out,dict(by_model=model_report,scope="secondary partition at the frozen model outputs",lock=sha(work/"SCORE_LOCK.json")))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("work",type=Path)
    p.add_argument("out",type=Path)
    a=p.parse_args()
    run(a.work,a.out)
