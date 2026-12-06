"""Whole-document paired effects for the frozen gate decomposition."""
import argparse
import json
from pathlib import Path

import numpy as np

from native_score import draws,summary
from native_tape import sha,write
from qualify_fit import SEEDS


def read(p):
    return json.loads(p.read_text())


def run(stage,out):
    q=sha(stage/"QUALIFIED.json")
    seeds=[read(stage/f"gate-audit-{s}.json") for s in SEEDS]
    choices=[read(stage/f"gate-choice-{s}.json") for s in SEEDS]
    for s,row,dev in zip(SEEDS,seeds,choices,strict=True):
        assert row["seed"]==dev["seed"]==s
        assert row["qualification"]==dev["qualification"]==q
        assert row["dev"]==sha(stage/f"gate-choice-{s}.json")
    result={}
    for cohort in ("WikiText","Senate","Gutenberg"):
        group=[s["final"][cohort]["groups"] for s in seeds]
        labels=sorted(group[0]["fixed/fixed"],key=int)
        assert len({s["final"][cohort]["tape"] for s in seeds})==1
        table={}
        for pair in group[0]:
            assert all(set(g[pair])==set(labels) for g in group)
            table[pair]=np.array([[g[pair][k] for k in labels] for g in group])
        denominator=table["fixed/fixed"][:,:,0]
        assert all(np.array_equal(a[:,:,0],denominator) for a in table.values())
        ix=draws(len(labels))
        options={
            "scalar_over_original_fixed": (("fixed/fixed",2),("fixed/fixed",1)),
            "learned_gate_over_scalar_on_product_votes": (("product/product",3),("product/product",2)),
            "learned_vote_over_fixed_with_matched_tuned_scalars": (("product/product",2),("product/fixed",2)),
            "learned_vote_over_fixed_with_frozen_product_gate": (("product/product",3),("product/fixed",3)),
            "product_body_over_fixed_body_under_original_controller": (("product/fixed",1),("fixed/fixed",1)),
            "full_product_over_tuned_original_body_and_vote": (("product/product",3),("fixed/fixed",2)),
        }
        effects={}
        for label,((proposed,u),(base,v)) in options.items():
            effects[label]=summary(table[base][:,:,v]-table[proposed][:,:,u],denominator,ix)
        result[cohort]=effects
    write(out,dict(qualification=q,scalar_by_seed={str(s):c["selected"] for s,c in zip(SEEDS,choices,strict=True)},
                   effects=result))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("run",type=Path)
    p.add_argument("out",type=Path)
    a=p.parse_args()
    run(a.run,a.out)
