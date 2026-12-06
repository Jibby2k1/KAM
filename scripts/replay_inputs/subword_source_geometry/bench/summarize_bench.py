"""Paired summaries for the frozen three public benchmark subsets."""
import argparse
import json
from pathlib import Path

import numpy as np

from prepare import sha_file
from summarize import ARMS, SEEDS, statistics, read

TASKS=("lambada","hellaswag","arc_easy")


def aggregate(root):
    stamp=sha_file(root/"SEALED.json")
    assert read(root/"SEALED.json")["bench"]==sha_file(root/"receipt.json")
    data={}
    for s in SEEDS:
        for m in ARMS:
            p=read(root/"run"/f"benchmark-{s}-{m}.json")
            assert p["seed"]==s and p["mode"]==m and p["seal"]==stamp
            data[s,m]=p["results"]
    result={}
    for task in TASKS:
        ids=tuple(data[SEEDS[0],"short"][task])
        rng=np.random.default_rng(143981)
        draws=rng.integers(len(ids),size=(20000,len(ids)))
        sw=rng.multinomial(3,np.full(3,1/3),size=len(draws)).T
        def extract(mode,key):
            rows=[data[s,mode][task] for s in SEEDS]
            assert all(tuple(d)==ids for d in rows)
            return np.array([[v[i][key] for i in ids] for v in rows],dtype=float)
        n=np.ones((len(SEEDS),len(ids)),dtype=float)
        tokens=extract("short","tokens")
        choices=extract("short","choices")
        arm_metrics={}
        probes=("exact_greedy",) if task=="lambada" else ("sum_choice","char_choice")
        for m in ARMS:
            np.testing.assert_array_equal(extract(m,"choices"),choices)
            np.testing.assert_array_equal(extract(m,"tokens"),tokens)
            scores={p:statistics(n,extract(m,p),draws,sw) for p in probes}
            if task=="lambada":
                stats=statistics(tokens,-extract(m,"ll"),draws,sw)
                scores.update(token_nll=stats,perplexity=float(np.exp(stats["mean"])))
            arm_metrics[m]=scores
        d={f"source_minus_query_{p}":statistics(n,extract("source",p)-extract("query",p),draws,sw)
           for p in probes}
        if task=="lambada":
            d["source_over_query_token_nll"]=statistics(tokens,extract("source","ll")-extract("query","ll"),draws,sw)
        result[task]=dict(items=len(ids),tokens=int(tokens[0].sum()),
              random_choice=None if task=="lambada" else float((1/choices).mean()),
              metrics=arm_metrics,paired=d)
    return dict(seal=stamp,tasks=result)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("root",type=Path)
    p.add_argument("out",type=Path)
    a=p.parse_args()
    a.out.write_text(json.dumps(aggregate(a.root),indent=2,sort_keys=True,allow_nan=False)+"\n")
