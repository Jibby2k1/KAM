#!/usr/bin/env python3
"""Replay compact selector coverage and compare the matched downstream readers."""
import argparse
from pathlib import Path

import numpy as np

from kam_adapter_preservation import SEEDS, digest
from kam_math_kl_protocol import write_json
from kam_paired_evidence_metrics import continuous_interval
from prepare_kam_compact_retrieve_read import CHUNKS, MODES, PROTOCOL, WIDTH
from prepare_kam_evidence_loss import read
from summarize_kam_answer_abstention_fit import ARMS, GROUNDED, OBJECTIVES, receipts, split_policy_receipts
from summarize_kam_candidate_free_deletion import metrics


def subsets(cases):
    return {
        "all":np.ones(len(cases),dtype=bool),
        "terminal_retained":np.asarray([not c["terminal_missing"] for c in cases]),
        "two_hop":np.asarray([c["depth"]==2 for c in cases]),
        "three_hop":np.asarray([c["depth"]==3 for c in cases]),
    }


def coverage(spec):
    cases=spec["cases"]
    families=np.asarray([c["family"] for c in cases])
    output={}
    for status in ("present","missing"):
        where={}
        for mode in MODES:
            values=[c["coverage"][status][mode] for c in cases]
            target=[]
            for case,value in zip(cases,values,strict=True):
                assert 0<=value["retained"]<=value["available"]<=case["depth"]
                assert value["all"]==(value["retained"]==case["depth"])
                target.append(value["retained"])
            where[mode]={"first_hop_recall":float(np.mean([v["r1"] for v in values])),
                "all_supports":float(np.mean([v["all"] for v in values])),
                "retained_of_available":float(sum(target)/sum(v["available"] for v in values))}
        diffs={k:np.asarray([(int(c["coverage"][status]["lexical"][k])-int(c["coverage"][status]["first_four"][k]))
                             for c in cases])[None,:] for k in ("r1","all")}
        output[status]={"selection":where,"paired_vs_first":{k:continuous_interval(d,families) for k,d in diffs.items()}}
    return output


def summarize(work,*,protected_only=False):
    policies=("protected",) if protected_only else ARMS
    manifest=work/"compact-retrieve-read"/"manifest.json"
    original=work/"native-generation"/"manifest.json"
    fitted=work/"answer-abstention-fit"/"manifest.json"
    spec=read(manifest)
    assert spec["original_native_fixture_sha256"]==digest(original)
    assert read(original)["fit_fixture_sha256"]==digest(fitted)
    assert (spec["protocol"],spec["width"],tuple(map(tuple,spec["chunks"])))==(PROTOCOL,WIDTH,CHUNKS)
    cases=spec["cases"]
    assert len(cases)==116 and set(spec["input_sha256"])==set(MODES)
    assert [(r["id"],r["family"]) for r in cases]==[(r["id"],r["family"]) for r in read(original)["cases"]]
    family=np.asarray([c["family"] for c in cases])
    expected=[(c["id"],s) for c in cases for s in ("present","missing")]
    fit,_,hashes=receipts(work,fitted)
    decoded,timing={},{}
    for (seed,arm),key in fit.items():
        values={(mode,policy):[] for mode in MODES for policy in policies}
        wall={k:[] for k in values}
        for shard,(first,last) in enumerate(CHUNKS):
            path=work/f"compact-retrieve-read-eval-{seed}-{arm}-{shard}.json"
            for receipt,policy_hint in split_policy_receipts(path,policies):
                raw=read(receipt)
                hashes[receipt.stem]=digest(receipt)
                assert all(raw[k]==v for k,v in key.items() if k!="protocol")
                assert raw["fit_protocol"]==key["protocol"] and raw["protocol"]==PROTOCOL
                assert raw.get("split_policy")==policy_hint
                assert (raw["test_fixture_sha256"],raw["shard"],raw["width"],raw["decode_cap"],raw["batch"])==(
                    digest(manifest),shard,WIDTH,24,4)
                assert set(raw["results"])==set(MODES)
                for mode,readers in raw["results"].items():
                    assert set(readers)==({policy_hint} if policy_hint else set(ARMS))
                    for policy,row in readers.items():
                        if policy not in policies:
                            continue
                        assert row["exact_future_mutation_logits"]==513024
                        assert [(r["id"],r["status"]) for r in row["records"]]==expected[first:last]
                        values[mode,policy].extend(row["records"])
                        wall[mode,policy].extend(row["elapsed_seconds_by_batch"])
        for mode,policy in values:
            assert len(values[mode,policy])==232 and len(wall[mode,policy])==58
            decoded[seed,arm,mode,policy]=metrics(values[mode,policy])
            timing[seed,arm,mode,policy]=wall[mode,policy]
    outcomes={}
    for arm in OBJECTIVES:
        out={}
        for policy in policies:
            tables={}
            for label,mask in subsets(cases).items():
                values={mode:{k:np.stack([decoded[s,arm,mode,policy][k][mask] for s in SEEDS])
                            for k in decoded[SEEDS[0],arm,mode,policy]} for mode in MODES}
                tables[label]={"size":int(mask.sum()),
                    "metrics":{mode:{k:{"mean":float(v.mean()),"by_seed":v.mean(axis=1).tolist()}
                                       for k,v in row.items()} for mode,row in values.items()},
                    "vs_first":{mode:{k:continuous_interval(data-values["first_four"][k],family[mask])
                                       for k,data in row.items()} for mode,row in values.items() if mode!="first_four"}}
            out[policy]={"subsets":tables,"batch_seconds_p50_p95":{
                mode:np.quantile(np.concatenate([timing[s,arm,mode,policy] for s in SEEDS]),[.5,.95]).tolist()
                for mode in MODES}}
        outcomes[arm]=out
    effect=outcomes[GROUNDED]["protected"]["subsets"]["all"]["vs_first"]["lexical"]["pair_correct"]
    primary=(effect["mean_delta"]>=.05 and effect["paired_family_bootstrap95_given_seeds"][0]>0
             and sum(d>0 for d in effect["by_seed"])>=2)
    return {"protocol":PROTOCOL,"fixture_sha256":digest(manifest),"raw_sha256":hashes,
            "outcomes":outcomes,"coverage":coverage(spec),"cpu_latency":spec["cpu_selection_ms_p50_p95"],
            "primary_gate":primary}


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("work",type=Path)
    p.add_argument("output",type=Path)
    p.add_argument("--protected-only",action="store_true")
    a=p.parse_args()
    write_json(a.output,summarize(a.work,protected_only=a.protected_only))
