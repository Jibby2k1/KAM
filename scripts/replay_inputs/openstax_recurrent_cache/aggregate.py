"""Report paired chapter estimates within each held OpenStax book."""
import argparse
import json
from pathlib import Path

import numpy as np

SEEDS=(881431,881449,881461)
CONTRASTS={
    "lexical_gain":("count","count_long"),
    "long_over_short":("count_short","count_long"),
    "far_alignment":("far_sham","count_long"),
    "decoder_lexical_gain":("decoder","decoder_long"),
    "recurrent_over_fixed":("count_long","recurrent"),
    "recurrent_over_stateless":("stateless","recurrent"),
    "state_ablation":("reset","recurrent"),
}


def summary(root):
    fitted=[json.loads((root/f"seed-{seed}/seal.json").read_text()) for seed in SEEDS]
    held=[json.loads((root/f"seed-{seed}/held.json").read_text()) for seed in SEEDS]
    output={"seeds":fitted,"domains":{}}
    for domain in held[0]["domains"]:
        rows=[r["domains"][domain] for r in held]
        if len({r["test_hash"] for r in rows})!=1:
            raise ValueError("changed held tape")
        domain_output={}
        for panel in rows[0]["tallies"]:
            items=[row["tallies"][panel] for row in rows]
            n=np.array(items[0]["chapter_counts"])
            if not all(np.array_equal(n,r["chapter_counts"]) for r in items):
                raise ValueError("changed chapter counts")
            use=n>0
            n=n[use]
            sums={arm:np.array([r["sums"][arm] for r in items])[:,use]
                  for arm in items[0]["sums"]}
            ix=np.random.default_rng(11804).integers(0,len(n),size=(4000,len(n)))
            totals=n[ix].sum(1)
            report={"nll":{arm:float(x.mean(axis=0).sum()/n.sum()) for arm,x in sums.items()},
                    "targets":int(n.sum()),"chapters":len(n),"contrasts":{}}
            for name,(base,other) in CONTRASTS.items():
                difference=sums[base]-sums[other]
                score=difference.mean(axis=0)
                bootstrap=score[ix].sum(1)/totals
                report["contrasts"][name]={
                    "gain":float(score.sum()/n.sum()),
                    "ci95":np.quantile(bootstrap,[.025,.975]).tolist(),
                    "seed_gains":(difference.sum(axis=1)/n.sum()).tolist(),
                }
            domain_output[panel]=report
        output["domains"][domain]=domain_output
    per_book=[r["all"]["contrasts"] for r in output["domains"].values()]
    def meets(panel,name,target):
        row=panel[name]
        return row["gain"]>=target and row["ci95"][0]>0
    output["fixed_gain_pass"]=all(meets(t,"lexical_gain",.03) for t in per_book)
    output["distinct_long_context_pass"]=all(meets(t,"long_over_short",0) and meets(t,"far_alignment",0)
                                             for t in per_book)
    output["recurrent_pass"]=all(meets(t,"recurrent_over_fixed",.005) and
                                 meets(t,"recurrent_over_stateless",.005) and
                                 meets(t,"state_ablation",0) for t in per_book)
    return output


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("data",type=Path);p.add_argument("output",type=Path);a=p.parse_args()
    a.output.write_text(json.dumps(summary(a.data),indent=2,sort_keys=True)+"\n")
