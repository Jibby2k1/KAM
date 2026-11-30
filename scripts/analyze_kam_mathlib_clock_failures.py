#!/usr/bin/env python3
"""Separate wrong declaration addresses from wrong editions in the frozen Mathlib scores."""

import argparse
from collections import defaultdict
from itertools import product
from pathlib import Path

import numpy as np

from audit_kam_natural_data import digest
from eval_kam_longbench_multifield import document_ci
from eval_kam_mathlib_clock import CLOCKS, LAYOUTS, NOISE, RUNS, SHARDS, SURFACES, winning
from kam_math_kl_protocol import write_json
from prepare_kam_qasper_sufficiency import read

PROTOCOL="kam-mathlib-clock-error-decomposition-v1"


def diagnostic(work,primary):
    lock=read(primary)
    a=work/"mathlib-clock-manifest.json"
    assert lock["raw_sha256"][a.stem]==digest(a)
    cases=read(a)["cases"]
    assert len(cases)==lock["n"]
    modules=np.asarray([r["module"] for r in cases])
    assert len(set(modules))==len(cases)
    roster=[[r["id"] for r in q["records"]] for q in cases]
    correct=np.asarray([[ids.index(q["clock_targets"][c]) for c in CLOCKS]
                        for q,ids in zip(cases,roster,strict=True)])
    reviewers=np.asarray([ids.index(q["review_decoy"]) for q,ids in zip(cases,roster,strict=True)])
    addresses=np.asarray([[r["module"]==q["module"] and r["name"]==q["name"] for r in q["records"]] for q in cases])
    assert np.all(addresses.sum(axis=1)==2) and np.all(np.take_along_axis(addresses,correct,axis=1))
    assert not np.take_along_axis(addresses,reviewers[:,None],axis=1).any()
    assert np.all(correct[:,0]!=correct[:,1])
    columns={(c,s,n,o):j for j,(c,s,n,o) in enumerate(LAYOUTS)}
    arms=defaultdict(list)
    for index,(_,_,arm) in enumerate(RUNS):
        entries=[]
        for shard in range(SHARDS):
            file=work/f"mathlib-clock-reader-{index}-{shard}.json"
            assert digest(file)==lock["raw_sha256"][file.stem]
            entries.extend(read(file)["records"])
        assert [entry["id"] for entry in entries]==[row["id"] for row in cases]
        values=np.asarray([entry["canonical_logits"] for entry in entries])
        assert values.shape==(len(cases),len(LAYOUTS),16)
        arms[arm].append(values)
    results={}
    for arm,stack in arms.items():
        x=np.stack(stack)
        metrics={}
        for surface,noise in product(SURFACES,NOISE):
            scores=np.stack([x[:,:,columns[c,surface,noise,False]]/2+x[:,:,columns[c,surface,noise,True]]/2
                             for c in CLOCKS],axis=2)
            maxima=scores==scores.max(axis=-1,keepdims=True)
            winner=scores.argmax(axis=-1)
            unique=maxima.sum(axis=-1)==1
            target=np.broadcast_to(correct[None,:,:],scores.shape[:-1])
            review=np.broadcast_to(reviewers[None,:,None],winner.shape)
            correct_addr=(maxima&addresses[None,:,None,:]).any(axis=-1)&unique
            full=winning(scores,target)
            among_address=winning(np.where(addresses[None,:,None,:],scores,-np.inf),target)
            assert not np.any(full&~among_address)
            addr_miss=unique&~correct_addr
            time_miss=correct_addr&~full
            tie=~unique
            assert np.all(full.astype(int)+addr_miss.astype(int)+time_miss.astype(int)+tie.astype(int)==1)
            both=full.all(axis=-1)
            recovered=among_address.all(axis=-1)
            name=f"{surface}-{noise}"
            assert np.isclose(lock["estimate"][arm][name]["paired_clock_accuracy"],both.mean())
            metrics[name]={"unique_wrong_address":addr_miss.mean(axis=(0,1)).tolist(),
                "unique_wrong_edition_at_right_address":time_miss.mean(axis=(0,1)).tolist(),
                "ties":tie.mean(axis=(0,1)).tolist(),"correct":full.mean(axis=(0,1)).tolist(),
                "review_decoy_selection":((winner==review)&unique).mean(axis=(0,1)).tolist(),
                "paired_clock_accuracy":float(both.mean()),"paired_with_matching_address_only":float(recovered.mean()),
                "matching_address_pair_gain":document_ci(recovered.astype(float)-both,modules)}
        results[arm]=metrics
    return {"protocol":PROTOCOL,"parent_summary_sha256":digest(primary),"source_sha256":digest(Path(__file__)),
        "modules":len(cases),"clock_order":CLOCKS,"results":results}


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for field in ("work","comparison_summary","output"):
        p.add_argument(field,type=Path)
    a=p.parse_args()
    write_json(a.output,diagnostic(a.work,a.comparison_summary))
