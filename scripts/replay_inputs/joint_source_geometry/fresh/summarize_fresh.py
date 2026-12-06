"""Apply the frozen joint-source rule to two independent corpora."""
import argparse
import json
from pathlib import Path

from summarize import SEEDS, MODES, aggregate, load, sha


def summarize(root):
    seal=sha(root/"CONFIRM.json")
    count=load(root/"count.json")
    assert count["seal"]==seal
    fits=load(root/"CONFIRM.json")["prior_fit"]
    held={}
    for seed in SEEDS:
        for m in MODES:
            r=load(root/"run"/f"fresh-{seed}-{m}.json")
            assert (r["seed"],r["mode"],r["seal"],r["fit"])==(seed,m,seal,fits[f"fit-{seed}-{m}.json"])
            held[(seed,m)]=r["scores"]
    result={}
    for k in ("book","fr"):
        q=aggregate(k,held)
        c=count["roles"][k]
        assert q["targets"]==sum(y[0] for y in c["groups"].values())
        assert q["documents"]==len(c["groups"])
        d=q["paired"]["source_over_query"]["all"]
        q["gate_pass"]=bool(d["mean"]>=.002 and d["ci"][0]>0 and sum(x>0 for x in d["per_seed"])>=2)
        q["count_baseline"]=c
        result[k]=q
    return dict(seal=seal,cohorts=result,advance=all(v["gate_pass"] for v in result.values()))


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("root",type=Path)
    p.add_argument("out",type=Path)
    a=p.parse_args()
    a.out.write_text(json.dumps(summarize(a.root),indent=2,sort_keys=True,allow_nan=False)+"\n")
