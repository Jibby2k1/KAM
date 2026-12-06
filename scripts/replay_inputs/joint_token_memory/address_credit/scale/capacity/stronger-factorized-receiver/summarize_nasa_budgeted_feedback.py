"""Verify and compare the restricted feedback policies on the reused NASA tape."""

import argparse
from hashlib import sha256
import json
from math import isfinite
from pathlib import Path

from summarize_nasa_natural import interval

POLICIES=("observed","explore","one_probe","full_feedback")


def sha(path):
    return sha256(path.read_bytes()).hexdigest()


def summarize(root,path,prior):
    data=json.loads(path.read_text())
    ref=json.loads(prior.read_text())
    assert data["code"]==sha(root/"nasa_budgeted_feedback.py")
    assert data["protocol"]==sha(root/"NASA_BUDGETED_FEEDBACK.md")
    assert data["baseline"]==sha(prior) and data["source"]==ref["source"]
    assert data["groups"]==ref["groups"] and len(data["groups"])==5
    rows=data["reports"]
    groups=data["groups"]
    seeds=data["seeds"]
    assert seeds==[41071,41081,41093,41113,41117]
    assert set(rows)==set(ref["reports"]) and len(rows)==12
    n=sum(row["n"] for row in rows.values())
    assert n==6144
    aliases=dict(short="short",full_feedback="feedback_one",recent="recent_one",
                 lexical="lexical_one",mean="mean_one",oracle="oracle_one")
    for host,row in rows.items():
        assert row["n"]==512 and all(map(isfinite,row.values()))
        for k,v in aliases.items():
            assert abs(row[k]-ref["reports"][host][v])<1e-7
        assert abs(row["explore"]-sum(row[f"explore_{i}"] for i in seeds)/len(seeds))<1e-7
    comparisons={f"{p}_vs_{b}":interval(rows,b,p,groups)
                 for p in POLICIES for b in ("recent","lexical","full_feedback") if p!=b}
    scores={key:sum(row[key] for row in rows.values())/n
            for key in (*POLICIES,"recent","lexical","mean","oracle")}
    for key in ("observed","one_probe",*(f"explore_{seed}" for seed in seeds)):
        assert all(4<=row[f"{key}_actions"]<=24 and 0<=row[f"{key}_switch"]<=508
                   for row in rows.values())
    state={key:dict(visited_actions=sum(row[f"{key}_actions"] for row in rows.values())/48,
                    switched=sum(row[f"{key}_switch"] for row in rows.values())/(48*127))
           for key in ("observed","one_probe",*(f"explore_{seed}" for seed in seeds))}
    return dict(source=data["source"],restore_feedback=data["baseline"],code=data["code"],
                protocol=data["protocol"],receipt=sha(path),groups=len(groups),reports=len(rows),
                targets=n,seeds=seeds,comparisons=comparisons,nll=scores,states=state,
                seed_gains={i:sum(row["recent"]-row[f"explore_{i}"] for row in rows.values())/n
                            for i in seeds},
                passed=[p for p in ("observed","explore") if comparisons[f"{p}_vs_recent"]["interval"][0]>0])


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for k in ("root","receipt","prior","out"):
        p.add_argument(k,type=Path)
    a=p.parse_args()
    a.out.write_text(json.dumps(summarize(a.root,a.receipt,a.prior),indent=2,sort_keys=True)+"\n")
