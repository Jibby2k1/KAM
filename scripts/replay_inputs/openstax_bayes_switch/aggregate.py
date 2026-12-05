"""Compute paired chapter-level intervals within each frozen held book."""
import argparse
import json
from pathlib import Path

import numpy as np

SEEDS=(881431,881449,881461)
CONTRASTS={
    "recurrence_over_stateless":("stateless","recurrent"),
    "bayes_over_count":("count","bayes"),
    "bayes_over_fixed_cache":("count_long","bayes"),
    "bayes_over_stateless":("stateless","bayes"),
    "bayes_over_recurrent":("recurrent","bayes"),
    "bayes_over_static_prior":("static_prior","bayes"),
    "bayes_over_no_switch":("no_switch","bayes"),
    "bayes_far_alignment":("far_sham","bayes"),
    "long_over_short":("count_short","count_long"),
}


def aggregate(source):
    rows=[json.loads((source/f"held-{seed}.json").read_text()) for seed in SEEDS]
    hashes={r["fit_seal_hash"] for r in rows}
    if len(hashes)!=1:
        raise ValueError("seeds did not share one policy seal")
    report={"fit_seal_hash":next(iter(hashes)),"domains":{}}
    for domain in rows[0]["domains"]:
        scores=[r["domains"][domain] for r in rows]
        if len({r["tape_sha256"] for r in scores})!=1:
            raise ValueError("different held byte tapes between seeds")
        whole={"tape_sha256":scores[0]["tape_sha256"],"panels":{},
               "effective_cache_weight":float(np.mean([r["effective_cache_weight_when_available"] for r in scores])),
               "log_forward_max_error":max(r["max_window_likelihood_difference"] for r in scores),
               "log_forward_checks":sum(r["log_forward_verified_windows"] for r in scores)}
        for name in scores[0]["tallies"]:
            panels=[r["tallies"][name] for r in scores]
            counts=np.array(panels[0]["chapter_counts"])
            if not all(np.array_equal(counts,p["chapter_counts"]) for p in panels):
                raise ValueError("seed-dependent chapter counts")
            valid=counts>0
            counts=counts[valid]
            sums={k:np.array([p["sums"][k] for p in panels])[:,valid] for k in panels[0]["sums"]}
            sample=np.random.default_rng(1883021).integers(0,len(counts),size=(4000,len(counts)))
            n=counts.sum()
            denom=counts[sample].sum(axis=1)
            contrasts={}
            for kind,(before,after) in CONTRASTS.items():
                dif=sums[before]-sums[after]
                delta=dif.mean(axis=0)
                reps=delta[sample].sum(axis=1)/denom
                contrasts[kind]={"gain":float(delta.sum()/n),
                                 "ci95":np.quantile(reps,[.025,.975]).tolist(),
                                 "seed_gains":(dif.sum(axis=1)/n).tolist()}
            whole["panels"][name]={"nll":{arm:float(src.mean(axis=0).sum()/n) for arm,src in sums.items()},
                                   "chapters":len(counts),"bytes":int(n),"contrasts":contrasts}
        report["domains"][domain]=whole
    lead=("bayes_over_stateless","bayes_over_recurrent")
    def passed(d):
        tests=d["panels"]["all"]["contrasts"]
        return all(tests[k]["gain"]>=.005 and tests[k]["ci95"][0]>0
                   and min(tests[k]["seed_gains"])>0 for k in lead)
    report["advance"]=all(passed(d) for d in report["domains"].values())
    return report


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("source",type=Path);p.add_argument("out",type=Path)
    a=p.parse_args()
    a.out.write_text(json.dumps(aggregate(a.source),indent=2,sort_keys=True)+"\n")
