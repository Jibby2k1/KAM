#!/usr/bin/env python3
"""Compute the exact observable-input ceiling of frozen paired QA fixtures."""
import argparse
from collections import Counter
from pathlib import Path

from kam_adapter_preservation import digest
from kam_math_kl_protocol import write_json
from kam_paired_evidence_metrics import answer_metrics
from prepare_kam_evidence_loss import read

PROTOCOL="kam-exact-paired-prompt-collision-v1"


def assess(spec,path,expected_sha):
    assert digest(path)==expected_sha
    records=read(path)
    rows=spec["cases"]
    assert len(records)==2*len(rows)
    same=[]
    ownership={}
    conflicts=set()
    for i,case in enumerate(rows):
        a,b=records[2*i:2*i+2]
        assert a["id"]==b["id"]==case["id"] and (a["status"],b["status"])==("present","missing")
        assert a["answers"]==b["answers"]
        assert not answer_metrics("INSUFFICIENT",a["answers"])[0]
        a_ids,b_ids=tuple(a["ids"]),tuple(b["ids"])
        assert len(a_ids)==len(b_ids)
        if a_ids==b_ids:
            same.append(case)
        for view in (a_ids,b_ids):
            other=ownership.setdefault(view,case["id"])
            if other!=case["id"]:
                conflicts.add(other)
                conflicts.add(case["id"])
    n=len(rows)
    assert n>0
    return {"examples":n,"distinct_input_pairs":n-len(same),"exact_collisions":len(same),
        "joint_deterministic_ceiling":(n-len(same))/n,"view_accuracy_ceiling":1-len(same)/(2*n),
        "ids":[case["id"] for case in same],"collision_depths":dict(Counter(r["depth"] for r in same)),
        "cases_with_cross_question_collision":len(conflicts)}


def evaluate(work):
    layouts={
        "candidate-free-deletion":("4096","8192"),
        "candidate-free-deletion-compact":("1024",),
        "native-generation":("8192",),
        "compact-retrieve-read":("first_four","lexical","annotated"),
        "conditioned-compact-read":("conditioned",),
    }
    results={}
    for layout,variants in layouts.items():
        folder=work/layout
        manifest=folder/"manifest.json"
        spec=read(manifest)
        results[layout]={"manifest_sha256":digest(manifest),"variants":{}}
        for name in variants:
            path=folder/f"tokens-{name}.json"
            supplied=spec["input_sha256"]
            pin=supplied if isinstance(supplied,str) else supplied[name]
            summary=assess(spec,path,pin)
            results[layout]["variants"][name]=summary
    return {"protocol":PROTOCOL,"results":results,"acceptance":"normalized exact answer vs exact INSUFFICIENT",
        "ceiling_assumptions":"deterministic output given exact prompt tokens and common reader settings"}


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("work",type=Path)
    p.add_argument("output",type=Path)
    a=p.parse_args()
    write_json(a.output,evaluate(a.work))
