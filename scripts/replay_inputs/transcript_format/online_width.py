"""Opened-only prequential pilot: update the width weight from prior observed tokens."""
import argparse
import json
from pathlib import Path

import numpy as np

from probe import numpy_data,sha
from score_capacity import distribution


def bayes(p12,p24):
    prior=np.log(.5)
    prefix12=np.r_[0.,np.cumsum(np.log(p12))]
    prefix24=np.r_[0.,np.cumsum(np.log(p24))]
    numer=np.logaddexp(prior+prefix12,prior+prefix24)
    lp=np.diff(numer)
    wide_before=np.exp((prior+prefix24-numer)[:-1])
    fixed=np.log1p(wide_before*(p24/p12-1))+np.log(p12)
    np.testing.assert_allclose(lp,fixed,atol=5e-10,rtol=0)
    regret=min(-prefix12[-1],-prefix24[-1])+numer[-1]
    assert regret>=-np.log(2)-1e-11
    return lp,wide_before


def run(previous):
    source=previous/"source-receipt.json"
    manifest=json.loads(source.read_text())
    models={}
    for model in ("distil","neo"):
        panels={}
        for label,d in manifest["domains"].items():
            tape=numpy_data(previous/f"{label}.npz",d["sha256"])
            wide=numpy_data(previous/f"wide-{label}.npz",d["wide"])
            seal=json.loads((previous/f"{model}-{label}.json").read_text())
            assert seal["source_receipt"]==sha(source)
            lp=numpy_data(previous/f"{model}-{label}.npz",seal["arrays"])["logp"]
            local=np.exp(lp.astype(np.float64))
            a,b=(distribution(x,local) for x in (tape,wide))
            p12=a["fixed"]
            p24=(1-a["gate"])*b["fresh"]+a["gate"]*a["hard"]
            groups={}
            for g in sorted(set(tape["groups"])):
                mask=tape["groups"]==g
                n,u=p12[mask].ravel(),p24[mask].ravel()
                a12,a24=np.log(n).sum(),np.log(u).sum()
                lp,trace=bayes(n,u)
                groups[g]={"targets":len(n),"wide_minus_narrow":float(a24-a12),
                           "online_gain_vs_fixed_wide":float(lp.sum()-a24),
                           "examplewise_oracle_gain_vs_wide":float(np.log(np.maximum(n,u)/u).sum()),
                           "wide_weight_last_prediction":float(trace[-1])}
            panels[label]=groups
        models[model]={k:{v:sum(row[v] for p in names for row in panels[p].values())
                          for v in ("targets","wide_minus_narrow","online_gain_vs_fixed_wide",
                                    "examplewise_oracle_gain_vs_wide")}
                       for k,names in {"transcripts":["rba"],"books":["adams","twain","jacobs"]}.items()}
        for group in models[model].values():
            group["online_gain_nats_subword"]=group["online_gain_vs_fixed_wide"]/group["targets"]
        models[model]["groups"]=panels
    return dict(source=sha(source),scope="exploratory earlier opened data; width prior reset to one half per group; no fitted parameters",
                models=models)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("previous",type=Path)
    p.add_argument("out",type=Path)
    a=p.parse_args()
    a.out.write_text(json.dumps(run(a.previous),sort_keys=True,indent=2)+"\n")
