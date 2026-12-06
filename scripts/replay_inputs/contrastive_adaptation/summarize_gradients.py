"""Open-source gradient audit summary using functionally identical parameter slots."""
import argparse
import json
from pathlib import Path

import numpy as np

from train import SEEDS,sha,write

AGES=(0,128,1024)


def gram_metrics(v):
    g=np.asarray(v)
    first=np.sqrt(max(0.,g[0,0]))
    contrast=np.sqrt(max(0.,g[1,1]))
    full=np.sqrt(max(0.,g[0,0]+2*g[0,1]+g[1,1]))
    if not first or not full:
        return None
    return {"contrast_ratio":float(contrast/first),
            "cosine":float(np.clip((g[0,0]+g[0,1])/(first*full),-1.,1.)),
            "joint_norm_share":float(np.sqrt(max(g[2,2],0.))/contrast) if contrast else None,
            "wrong_norm_share":float(np.sqrt(max(g[3,3],0.))/contrast) if contrast else None,
            "joint_wrong_cosine":float(np.clip(g[2,3]/np.sqrt(g[2,2]*g[3,3]),-1.,1.))
            if g[2,2]>0 and g[3,3]>0 else None}


def summarize(root,prior):
    p={}
    receipts={}
    for s in SEEDS:
        f=root/f"gradient-{s}.json"
        r=json.loads(f.read_text())
        if (r["checkpoint_seal"]!=sha(prior/f"seed-{s}/seal.json") or
                r["fit_source"]!=sha(prior.parents[0]/"retained-joint/fit-source.json")):
            raise ValueError("gradient capture references unknown source or weights")
        p[str(s)]={}
        for age in AGES:
            rec=r["ages"][str(age)]
            docs=rec["documents"]
            metrics={k:gram_metrics(v["gram"]) for k,v in docs.items()}
            agg=gram_metrics(rec["aggregate_gram"])
            overall={n:int(sum(v[n] for v in docs.values())) for n in ("target_count","supported","joint","wrong")}
            p[str(s)][str(age)]={"aggregate":agg,"counts":overall,
                                 "document_ratio_quantiles":np.quantile(
                                     [v["contrast_ratio"] for v in metrics.values() if v],[.1,.5,.9]).tolist(),
                                 "by_layer":{k:gram_metrics(v) for k,v in rec["by_layer"].items()}}
        receipts[str(s)]=sha(f)
    write(root/"gradient-summary.json",{"seeds":p,"receipts":receipts})


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    p.add_argument("prior",type=Path)
    a=p.parse_args()
    summarize(a.root,a.prior)
