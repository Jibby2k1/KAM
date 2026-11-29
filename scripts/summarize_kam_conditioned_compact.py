#!/usr/bin/env python3
"""Compare conditioned and blind compact reading at identical fitted checkpoints."""
import argparse
from pathlib import Path

import numpy as np

from kam_adapter_preservation import SEEDS, digest
from kam_math_kl_protocol import write_json
from kam_paired_evidence_metrics import continuous_interval
from prepare_kam_compact_retrieve_read import CHUNKS, WIDTH
from prepare_kam_conditioned_compact import DIRECTORY, PROTOCOL
from prepare_kam_evidence_loss import read
from summarize_kam_answer_abstention_fit import GROUNDED, receipts
from summarize_kam_candidate_free_deletion import metrics
from summarize_kam_compact_retrieve_read import subsets


def summarize(work):
    fixture=work/DIRECTORY/"manifest.json"
    comparison=work/"compact-retrieve-read"/"manifest.json"
    cpu=work/"conditioned-native-retrieval.json"
    spec=read(fixture)
    assert spec["protocol"]==PROTOCOL and spec["unconditioned_1k_sha256"]==digest(comparison)
    assert spec["cpu_conditioned_sha256"]==digest(cpu)
    assert spec["conditioned_selector"]=={k:read(cpu)["selected"][k] for k in ("alpha","beta")}
    cases=spec["cases"]
    key_fields=("id","family","depth","terminal_missing")
    assert [tuple(c[k] for k in key_fields) for c in cases]==[
        tuple(c[k] for k in key_fields) for c in read(comparison)["cases"]]
    fits,_,hashes=receipts(work,work/"answer-abstention-fit"/"manifest.json")
    expected=[(r["id"],s) for r in cases for s in ("present","missing")]
    cells=[]
    elapsed={"lexical":[],"conditioned":[]}
    for seed in SEEDS:
        key=fits[seed,GROUNDED]
        seen={k:[] for k in elapsed}
        for shard,(first,last) in enumerate(CHUNKS):
            original=work/f"compact-retrieve-read-eval-{seed}-{GROUNDED}-{shard}-protected.json"
            after=work/f"conditioned-compact-eval-{seed}-{GROUNDED}-{shard}.json"
            base, trial=map(read,(original,after))
            assert base["split_policy"]==trial["reader"]=="protected"
            assert trial["protocol"]==PROTOCOL
            for raw,path,manifest in ((base,original,comparison),(trial,after,fixture)):
                hashes[path.stem]=digest(path)
                assert all(raw[k]==v for k,v in key.items() if k!="protocol")
                assert raw["fit_protocol"]==key["protocol"]
                assert (raw["test_fixture_sha256"],raw["width"],raw["shard"],raw["batch"],raw["decode_cap"])==(
                    digest(manifest),WIDTH,shard,4,24)
            for mode,row in (("lexical",base["results"]["lexical"]["protected"]),("conditioned",trial["results"])):
                assert row["exact_future_mutation_logits"]==513024
                values=row["records"]
                assert [(r["id"],r["status"]) for r in values]==expected[first:last]
                seen[mode].extend(values)
                elapsed[mode].extend(row["elapsed_seconds_by_batch"])
        cells.append({mode:metrics(values) for mode,values in seen.items()})
    frozen=read(cpu)["cases"]
    assert [r["id"] for r in cases]==[r["id"] for r in frozen]
    family=np.asarray([r["family"] for r in cases])
    linked=np.asarray([r["native_forward_link"] for r in frozen])
    tables={}
    for label,mask in (subsets(cases)|{"linked":linked,"unlinked":~linked}).items():
        a,b=({k:np.stack([r[mode][k][mask] for r in cells]) for k in cells[0][mode]} for mode in elapsed)
        tables[label]={"size":int(mask.sum()),
            "metrics":{name:{k:{"mean":float(x.mean()),"by_seed":x.mean(axis=1).tolist()} for k,x in raw.items()}
                       for name,raw in (("lexical",a),("conditioned",b))},
            "paired":{k:continuous_interval(b[k]-a[k],family[mask]) for k in a}}
    delta=tables["all"]["paired"]
    joint=delta["pair_correct"]
    passed=(joint["mean_delta"]>=.05 and joint["paired_family_bootstrap95_given_seeds"][0]>0.
            and sum(d>0 for d in joint["by_seed"])>=2
            and delta["answer_em_present"]["paired_family_bootstrap95_given_seeds"][0]>-.05)
    return {"protocol":PROTOCOL,"fixture_sha256":digest(fixture),"raw_sha256":hashes,
            "outcomes":tables,"primary_gate":passed,
            "gpu_batch_seconds_p50_p95":{k:np.quantile(v,[.5,.95]).tolist() for k,v in elapsed.items()},
            "conditioned_cpu_ms_p50_p95":spec["cpu_selection_ms_p50_p95"]}


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("work",type=Path)
    p.add_argument("output",type=Path)
    a=p.parse_args()
    write_json(a.output,summarize(a.work))
