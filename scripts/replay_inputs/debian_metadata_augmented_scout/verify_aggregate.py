#!/usr/bin/env python3
"""Verify paired counters, profile scope and score-readback lineage."""
import ast
from hashlib import sha256
import json
from pathlib import Path


ROOT=Path(__file__).resolve().parent


def load(name):
    return json.loads((ROOT/name).read_bytes())


def digest(name):
    return sha256((ROOT/name).read_bytes()).hexdigest()


def main():
    aggregate="aggregate-receipt.json"
    summary=load(aggregate)
    seal,lock,prep=map(load,("rank-seal.json","run-lock.json","preparation-receipt.json"))
    assert digest(aggregate)==digest("independent-score-readback.json")
    assert summary["rank_sha256"]==seal["rank_sha256"]==digest("restricted/ranks.json.gz")
    assert summary["lock_sha256"]==seal["lock_sha256"]==prep["lock_sha256"]==digest("run-lock.json")
    assert seal["prepare_sha256"]==digest("preparation-receipt.json")
    assert lock["script_sha256"]==digest("metadata_scout.py")
    assert summary["cases"]==summary["exact_verbatim_registry_both_dates"]==163
    assert summary["original_synopsis_rank_records_reproduced"]["lexical"]==652
    assert summary["profile_fields"]==lock["fields"]==["Package","Source","Section","Provides"]
    assert summary["no_new_downloads_training_hpg_or_natural_evaluation"]
    assert prep["original_candidate_ids_and_counts_verified"] and prep["no_body_or_version_fields_encoded"]
    for capture in summary["aggregate_candidate_profile_counts"]:
        assert capture["count"]==capture["fields_retained_counts"]["Package_nonempty"]
    for lane,methods in summary["quality"].items():
        for arm,depths in methods.items():
            last=[0,0]
            for key in ("16","32","64","128"):
                details=depths[key]
                change=details["contingency"]
                assert sum(change.values())==summary["cases"]
                for i,label in enumerate(("baseline","metadata")):
                    hits=details[label]
                    assert last[i]<=hits["joint"]<=min(hits["early"],hits["late"])<=summary["cases"]
                    assert hits["joint"]==change.get("both",0)+change.get("loss" if i==0 else "rescue",0)
                    last[i]=hits["joint"]
    source=ast.parse((ROOT/"metadata_scout.py").read_text())
    funcs={entry.name:entry for entry in source.body if isinstance(entry,ast.FunctionDef)}
    assert all(not any(cue in entry.value for cue in ("paired-labels","prior/","typed-input")) for entry in ast.walk(funcs["rank"])
               if isinstance(entry,ast.Constant) and isinstance(entry.value,str))
    scorer=funcs["score"]
    binding=min(entry.lineno for entry in ast.walk(scorer) if isinstance(entry,ast.Assert))
    first_label=min(entry.lineno for entry in ast.walk(scorer) if isinstance(entry,ast.Constant)
                    and isinstance(entry.value,str) and "paired-labels" in entry.value)
    assert binding<first_label
    print(json.dumps({"verified":True,"replayed_aggregate_sha256":digest(aggregate),"sealed_rank_sha256":seal["rank_sha256"]},sort_keys=True))


if __name__=="__main__":
    assert __debug__
    main()
