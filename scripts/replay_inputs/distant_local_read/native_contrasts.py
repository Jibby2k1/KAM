"""Separate the native length comparison from the position-shift control."""
import argparse
from pathlib import Path

import numpy as np

from score_distant import check, compute, estimate, read, sha, write


def run(work,out):
    seal=read(work/"SCORE_LOCK.json")
    assert seal["source"]==sha(work/"sources.json")
    assert seal["capture"]==sha(work/"CAPTURE_LOCK.json")
    assert seal["score"]==sha(work/"score_distant.py")
    source=read(work/"sources.json")["domains"]
    scored=read(work/"results.json")
    assert scored["lock"]==sha(work/"SCORE_LOCK.json")
    assert sha(work/"token-classes.npy")==read(work/"sources.json")["classes"]
    kinds=np.load(work/"token-classes.npy",allow_pickle=False)
    report={}
    contrasts=(("native512","native128"),("aligned128","native128"),
               ("native512","local24"),("native512","full24"),("long_with_full","native512"))
    for model in ("distil","neo"):
        docs={}
        for key,row in source.items():
            receipt=read(work/f"{model}-{key}.json")
            assert receipt["tape"]==row["sha256"] and receipt["lock"]==seal["capture"]
            caps=check(work/f"{model}-{key}.npz",receipt["sha256"])
            data=check(work/f"tape-{key}.npz",row["sha256"])
            docs[key]=compute(data,caps,np.ones(row["targets"]),kinds)
        report[model]={g:{f"{a}_vs_{b}":estimate({k:v for k,v in docs.items() if g=="all" or source[k]["family"]==g},a,b)
                               for a,b in contrasts}
                       for g in ("all","books","debates")}
    write(out,dict(model=report,paired_results=sha(work/"results.json")))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("work",type=Path)
    p.add_argument("out",type=Path)
    a=p.parse_args()
    run(a.work,a.out)
