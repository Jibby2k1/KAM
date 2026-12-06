"""Inspect source concentration without refitting or changing the registered gate."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np


def audit(path):
    d=json.loads(path.read_text())
    seeds=sorted(d["panels"])
    result={}
    for domain in ("ecb","dubois","keller"):
        arms=[d["panels"][s][domain]["arms"] for s in seeds]
        groups=sorted(arms[0]["fixed"]["groups"])
        n=np.array([arms[0]["fixed"]["groups"][g][0] for g in groups])
        delta=np.array([[a["full_full"]["groups"][g][1]-a["lexical_full"]["groups"][g][1]
                         for g in groups] for a in arms])
        rng=np.random.default_rng(400122)
        draw=rng.integers(len(groups),size=(10000,len(groups)))
        pooled=delta.mean(0)
        ci=np.quantile(pooled[draw].sum(-1)/n[draw].sum(-1),[.025,.975])
        lo=(pooled.sum()-pooled)/(n.sum()-n)
        max_index=int(np.argmax(pooled))
        result[domain]=dict(targets=int(n.sum()),groups=len(groups),positive_groups=int((pooled>0).sum()),
                            nll_gain=float(pooled.sum()/n.sum()),ci95=ci.tolist(),
                            seed_gains=(delta.sum(-1)/n.sum()).tolist(),
                            total_gain=float(pooled.sum()),leave_one_group_out_range=[float(lo.min()),float(lo.max())],
                            strongest_group=groups[max_index],strongest_group_total=float(pooled[max_index]))
    book=sum(result[k]["total_gain"] for k in ("dubois","keller"))
    return dict(results_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),sources=result,
                keller_fraction_of_pooled_book_gain=result["keller"]["total_gain"]/book)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("results",type=Path)
    p.add_argument("out",type=Path)
    a=p.parse_args()
    a.out.write_text(json.dumps(audit(a.results),sort_keys=True,indent=2)+"\n")
