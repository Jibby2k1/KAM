#!/usr/bin/env python3
"""Audit exactly one removed support in disjoint native sufficiency fitting data."""
import argparse
from collections import Counter
from pathlib import Path

from audit_kam_natural_data import stable
from kam_adapter_preservation import digest
from kam_math_kl_protocol import write_json
from prepare_kam_evidence_loss import read
from prepare_kam_long_sparse import load_locked_tokenizer
from prepare_kam_musique_answerability import CLASSES
from prepare_kam_musique_oracle_answerability import make_case

PROTOCOL = "kam-fit-paired-sufficiency-v1"
LAYOUTS = {f"{w}-{p}":w for w in (4096,8192) for p in ("early","late")}
DEPTHS = (2,3)
MINIMUM_PER_DEPTH = 24


def prepare(root, work):
    base = work/"native-sufficiency-broad"
    source, manifest = base/"fit"/"native-pairs.json", base/"fit"/"manifest.json"
    test = base/"test"/"manifest.json"
    exact = work/"musique-oracle-answerability"/"manifest.json"
    locked, paper, parent = map(read,(manifest,test,exact))
    gate = read(base/"input-audit.json")
    assert gate["passed"] and gate["fit_manifest_sha256"]==digest(manifest)
    assert gate["test_manifest_sha256"]==digest(test) and locked["raw_cases_sha256"]==digest(source)
    tokenizer, tok = load_locked_tokenizer(root)
    assert locked["tokenizer_sha256"]==paper["tokenizer_sha256"]==parent["tokenizer_sha256"]==digest(tok)
    for key in ("id","family"):
        fit_ids={r[key] for r in locked["cases"]}
        assert fit_ids.isdisjoint({r[key] for r in paper["cases"]+parent["cases"]})
    by_id={r["id"]:r for r in read(source)["cases"]}
    available=[by_id[r["id"]] for r in locked["cases"]]
    pool={d["id"]:d for r in available for status in CLASSES for d in r[status]}
    source_by_depth={d:Counter() for d in DEPTHS}
    candidates=[]
    for frozen,row in zip(locked["cases"],available,strict=True):
        d=row["depth"]
        assert d==frozen["depth"] and row["id"]==frozen["id"] and row["removed_step"]==frozen["removed_step"]
        assert row["removed_step"] in frozen["missing_steps"]
        source_by_depth[d]["available"]+=1
        assembled=make_case(tokenizer,row,frozen,pool,layouts=LAYOUTS)
        if assembled is None:
            continue
        prompts, info=assembled
        source_by_depth[d]["equal_width_replacement"]+=1
        if info["same_witness_elsewhere"]:
            continue
        source_by_depth[d]["no_other_literal_witness"]+=1
        candidates.append((prompts,info))
    n=min(sum(item["depth"]==d for _,item in candidates) for d in DEPTHS)
    out=work/"paired-sufficiency-fit"
    out.mkdir(exist_ok=True)
    result={"protocol":PROTOCOL,"supply":source_by_depth,"paired_per_depth":n,"passed":n>=MINIMUM_PER_DEPTH,
            "native_fit_sha256":digest(manifest),"native_test_sha256":digest(test),"exact_holdout_sha256":digest(exact)}
    write_json(out/"eligibility.json",result)
    if not result["passed"]:
        print(result,flush=True)
        return
    chosen = [item for d in DEPTHS for item in sorted(
        (r for r in candidates if r[1]["depth"]==d),key=lambda v:stable(PROTOCOL+v[1]["id"]))[:n]]
    payload={}
    for layout in LAYOUTS:
        dest=out/f"answerability-{layout}.json"
        write_json(dest,[p for sample,_ in chosen for p in sample[layout]])
        payload[layout]=digest(dest)
    write_json(out/"manifest.json",result | {"layouts":LAYOUTS,"input_sha256":payload,"tokenizer_sha256":digest(tok),
                                           "cases":[case for _,case in chosen]})
    print(f"Exactly one removed support in {2*n} cases ({n} per depth).",flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    p.add_argument("work",type=Path)
    a=p.parse_args()
    prepare(a.root,a.work)
