"""Fit an exploratory scalar width mixture only on the formerly opened corpus."""
import argparse
import json
from pathlib import Path

import numpy as np

from probe import numpy_data,sha
from score_capacity import distribution


def optimize(old,wide):
    d=wide-old

    def slope(a):
        return float(-np.mean(d/(old+a*d)))

    assert min(old.min(),wide.min())>0.
    if slope(0)>=0:
        alpha=0.
    elif slope(1)<=0:
        alpha=1.
    else:
        lo,hi=0.,1.
        for _ in range(52):
            mid=(lo+hi)/2
            if slope(mid)<0:
                lo=mid
            else:
                hi=mid
        alpha=(lo+hi)/2
    mixed=old+alpha*d
    oracle=np.maximum(old,wide)
    return dict(targets=old.size,alpha=alpha,end_slopes=[slope(0),slope(1)],
                narrow_ppl=float(np.exp(-np.log(old).mean())),wide_ppl=float(np.exp(-np.log(wide).mean())),
                scalar_gain_over_wide=float(np.log(mixed/wide).mean()),
                oracle_gain_over_wide=float(np.log(oracle/wide).mean()))


def audit(previous):
    receipt=previous/"source-receipt.json"
    d=json.loads(receipt.read_text())
    scores={}
    for model in ("distil","neo"):
        values={}
        for label,m in d["domains"].items():
            p=previous/f"{model}-{label}.json"
            c=json.loads(p.read_text())
            assert c["source_receipt"]==sha(receipt)
            local=np.exp(numpy_data(previous/f"{model}-{label}.npz",c["arrays"])["logp"].astype(np.float64))
            little=distribution(numpy_data(previous/f"{label}.npz",m["sha256"]),local)
            wide=distribution(numpy_data(previous/f"wide-{label}.npz",m["wide"]),local)
            p12=little["fixed"]
            p24=(1-little["gate"])*wide["fresh"]+little["gate"]*little["hard"]
            values[label]=(p12.ravel(),p24.ravel())
        scores[model]={}
        for label,panels in {"transcripts":["rba"],"books":["adams","twain","jacobs"]}.items():
            scores[model][label]=optimize(*(np.concatenate([values[p][i] for p in panels]) for i in (0,1)))
    return dict(scope="outcome-aware scalar oracle on the earlier opened capacity study only",
                source=sha(receipt),models=scores)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("previous",type=Path)
    p.add_argument("out",type=Path)
    a=p.parse_args()
    a.out.write_text(json.dumps(audit(a.previous),indent=2,sort_keys=True)+"\n")
