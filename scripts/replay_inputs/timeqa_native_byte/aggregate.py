"""Pair held models and resample entire articles on the frozen test tape."""
import argparse
import json
from pathlib import Path

import numpy as np

SEEDS=(881431,881449,881461)
CONTRASTS={
    "plain_to_blind":("base","blind"),
    "plain_to_dated":("base","dated"),
    "blind_to_dated":("blind","dated"),
    "date_sham_to_native":("dated_sham","dated"),
    "date_removal_to_native":("dated_removed","dated"),
}


def summarize(input_dir):
    receipts=[json.loads((input_dir/f"seed-{seed}/held.json").read_text()) for seed in SEEDS]
    digests={x["test_hash"] for x in receipts}
    if len(digests)!=1:
        raise ValueError("held test tapes differ")
    result={"test_hash":next(iter(digests)),"seed_runs":[{
        k:r[k] for k in ("seed","seal_hash","fits","checkpoints","parameters")
    } for r in receipts],"panels":{}}
    for subset in receipts[0]["pooled"]:
        items=[r["pooled"][subset] for r in receipts]
        counts=np.array(items[0]["article_counts"])
        if not all(np.array_equal(counts,x["article_counts"]) for x in items):
            raise ValueError("paired article counts changed")
        names=list(items[0]["nll_sums"])
        raw={arm:np.array([x["nll_sums"][arm] for x in items]) for arm in names}
        n=counts.sum()
        ix=np.random.default_rng(57311).integers(0,len(counts),size=(4000,len(counts)))
        totals=counts[ix].sum(1)
        one={
            "bytes":int(n),"articles_with_targets":int(np.sum(counts>0)),
            "nll":{arm:float(values.mean(axis=0).sum()/n) for arm,values in raw.items()},
            "date_matching_attention_mass":{
                key:float(np.mean([i["matching_date_mass"][key] for i in items]))
                for key in items[0]["matching_date_mass"]
            },
            "contrasts":{},
        }
        for name,(before,after) in CONTRASTS.items():
            paired=raw[before]-raw[after]
            flat=paired.mean(0)
            estimates=flat[ix].sum(1)/totals
            one["contrasts"][name]={"gain":float(flat.sum()/n),
                                    "ci95":np.quantile(estimates,[.025,.975]).tolist(),
                                    "seed_gains":(paired.sum(axis=1)/n).tolist()}
        one["perplexity_per_byte"]={arm:float(np.exp(nll)) for arm,nll in one["nll"].items()}
        result["panels"][subset]=one
    primary=result["panels"]["all"]["contrasts"]["blind_to_dated"]
    mech=result["panels"]["conflicting_date"]["contrasts"]["date_sham_to_native"]
    result["advance"]=bool(primary["gain"]>=.005 and primary["ci95"][0]>0
                           and min(primary["seed_gains"])>0 and mech["ci95"][0]>0)
    return result


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("receipts",type=Path);p.add_argument("output",type=Path)
    a=p.parse_args()
    a.output.write_text(json.dumps(summarize(a.receipts),indent=2,sort_keys=True,allow_nan=False)+"\n")
