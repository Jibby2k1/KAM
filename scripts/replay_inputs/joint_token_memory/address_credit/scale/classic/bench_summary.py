"""Aggregate classic task scores with matched benchmark items and seeds."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from summarize import ARMS,SEEDS,interval,read

TASKS=("lambada","hellaswag","arc_easy")


def summarize(folder):
    seal=hashlib.sha256((folder/"SEALED.json").read_bytes()).hexdigest()
    groups=read(folder/"receipt.json")["tasks"]
    rows={}
    for arm in ARMS:
        rows[arm]=[]
        for seed in SEEDS:
            row=read(folder/"result"/f"{seed}-{arm}.json")
            assert (row["arm"],row["seed"],row["seal"])==(arm,seed,seal)
            rows[arm].append(row["scores"])
    out={}
    for task in TASKS:
        ids=list(map(str,groups[task]["retained"]))
        wanted=("exact_greedy",) if task=="lambada" else ("sum_choice","char_choice")
        for replays in rows.values():
            assert all(set(x[task])==set(ids) for x in replays)
        def metric(m):
            return {a:np.asarray([[r[task][id_][m] for id_ in ids] for r in x],dtype=float) for a,x in rows.items()}
        denom=np.ones((3,len(ids)))
        rng=np.random.default_rng(64192)
        h=rng.multinomial(len(ids),np.full(len(ids),1/len(ids)),size=15000)
        s=rng.multinomial(3,np.full(3,1/3),size=len(h))
        outcomes={}
        for lab in wanted:
            one=metric(lab)
            outcomes[lab]=dict(scores={a:float(x.mean()) for a,x in one.items()},
              positive_deltas={a:interval(one["positive"]-one[a],denom,h,s) for a in ARMS if a!="positive"})
        ll=metric("ll")
        nt=metric("tokens")
        assert all(np.array_equal(x,nt["dot"]) for x in nt.values())
        log_loss={a:float(-ll[a].sum()/nt[a].sum()) for a in ARMS}
        chance=None
        if task!="lambada":
            choice=metric("choices")
            assert all(np.array_equal(x,choice["dot"]) for x in choice.values())
            chance=float(np.mean(1/choice["dot"]))
        out[task]=dict(items=len(ids),dropped=len(groups[task]["excluded"]),
                      no_32_token_string=len(groups[task]["no_32_token_string"]),random_choice=chance,
                      results=outcomes,nll=log_loss,perplexity={a:float(np.exp(v)) for a,v in log_loss.items()})
    return dict(seal=seal,tasks=out)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("folder",type=Path)
    p.add_argument("out",type=Path)
    a=p.parse_args()
    a.out.write_text(json.dumps(summarize(a.folder),sort_keys=True,indent=2,allow_nan=False)+"\n")
