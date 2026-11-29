#!/usr/bin/env python3
"""Replay the independent 2Wiki question-only route comparison."""
import argparse
from pathlib import Path

from kam_adapter_preservation import SEEDS, digest
from kam_math_kl_protocol import write_json
from kam_route_supervision_protocol import OBJECTIVES
from prepare_kam_evidence_loss import read
from prepare_kam_query_routing_fit import CUES, PROTOCOL
from summarize_kam_question_route import MATCHED, coverage


def summarize(work):
    folder=work/"question-route-2wiki"
    fixture=folder/"manifest.json"
    spec=read(fixture)
    gate=read(folder/"query-eligibility.json")
    assert spec["protocol"]==PROTOCOL and gate["passed"] and gate["per_link"]==20
    pairs=spec["pairs"]
    assert len(pairs)==len({r["id"] for r in pairs})==20 and sum(r["linked"] for r in pairs)==10
    data, hashes = {}, {}
    for seed in SEEDS:
        match = None
        for obj in OBJECTIVES:
            name=f"{seed}-{obj}"
            fit=read(work/f"question-route-train-{name}.json")
            source=work/f"question-route-2wiki-{name}.json"
            record=read(source)
            assert record["protocol"]==PROTOCOL and record["fixture_sha256"]==digest(fixture)
            assert (record["seed"], record["objective"], record["adapter_sha256"])==(
                seed,obj,fit["adapter_sha256"])
            same={k:record[k] for k in MATCHED}
            assert all(fit[k]==v for k,v in same.items())
            if match is None:
                match=same
            else:
                assert match==same
            for tag,_,_ in CUES:
                assert [r["id"] for r in record["route_outcomes"][tag]]==[r["id"] for r in pairs]
            data[seed,obj]=record
            hashes[source.stem]=digest(source)
    metrics=coverage(data,pairs)
    score=metrics["overall"]["matched_delta"]
    return {"protocol":PROTOCOL,"fixture_sha256":digest(fixture),"raw_sha256":hashes,
            "confirmation_pass":(score["mean_delta"]>=.1 and score["paired_family_bootstrap95_given_seeds"][0]>0
                                 and all(d>0 for d in score["by_seed"])),
            "results":metrics}


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("work",type=Path)
    p.add_argument("output",type=Path)
    a=p.parse_args()
    write_json(a.output,summarize(a.work))
