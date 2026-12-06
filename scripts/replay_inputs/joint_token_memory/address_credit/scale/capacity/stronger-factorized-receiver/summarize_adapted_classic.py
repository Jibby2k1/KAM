"""Aggregate item-and-seed paired differences on the locked classic panels."""
import argparse
from pathlib import Path

import numpy as np

from fit_stronger import SEEDS, read, sha, write

DRAWS=10000
TASKS=("lambada","hellaswag","arc_easy")
ARMS=("native","factorized","mixture","adapter_only")


def run(root):
    lock=root/"STRONGER_CLASSIC_SEAL.json"
    tasks={}
    for task in TASKS:
        runs=[]
        for seed in SEEDS:
            d=read(root/"classic_adapted"/f"{task}-{seed}.json")
            assert (d["task"],d["seed"],d["seal"])==(task,seed,sha(lock))
            assert d["code"]==sha(root/"score_adapted_classic.py")
            runs.append(d["arms"])
        ids=sorted(runs[0]["native"])
        assert len(ids)==512
        assert all(set(r)==set(ARMS) and all(v.keys()==runs[0]["native"].keys() for v in r.values())
                   for r in runs)
        avg={}
        gen=np.random.default_rng(208089)
        items=gen.multinomial(len(ids),np.full(len(ids),1/len(ids)),size=DRAWS)
        seeds=gen.multinomial(len(SEEDS),np.full(len(SEEDS),1/len(SEEDS)),size=DRAWS)
        for metric in ("exact_greedy",) if task=="lambada" else ("sum_choice","char_choice"):
            mats={arm:np.array([[r[arm][k][metric] for r in runs] for k in ids],dtype=float) for arm in ARMS}
            mat=mats["native"]
            assert np.array_equal(mat,np.repeat(mat[:,:1],len(SEEDS),axis=1))
            for ar,m in mats.items():
                assert bool(np.isin(m,[0,1]).all())
            def contrast(a,b):
                diff=mats[a]-mats[b]
                points=100*diff.mean(axis=0)
                draws=100*((items@diff)*seeds).sum(1)/(len(ids)*len(SEEDS))
                return dict(gain_pp=float(points.mean()),interval_pp=np.quantile(draws,[.025,.975]).tolist(),
                            seed_gain_pp=points.tolist())
            avg[metric]=dict(scores={a:dict(accuracy=float(z.mean()),counts=z.sum(0).astype(int).tolist())
                                     for a,z in mats.items()},
                            contrasts={f"{a}_vs_{b}":contrast(a,b) for a,b in
                                      (("factorized","native"),("mixture","native"),
                                       ("adapter_only","native"),("factorized","mixture"))})
        tasks[task]=dict(items=len(ids),metrics=avg)
    write(root/"STRONGER_CLASSIC_ADAPTED_RESULTS.json",dict(tasks=tasks,seal=sha(lock),draws=DRAWS,
                                                           code=sha(Path(__file__))))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    run(p.parse_args().root)
