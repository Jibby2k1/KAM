#!/usr/bin/env python3
"""Replay the locked 8K layer-budget replication and its primary decision."""
import argparse
import json
from pathlib import Path

import numpy as np

from kam_adapter_preservation import SEEDS,digest
from kam_math_kl_protocol import write_json
from summarize_kam_causal_proxy_tiles import timing
from summarize_kam_distant_ablation import margin_panel
from summarize_kam_evidence_pins import retrieval_summary

PROTOCOL="kam-hotpot-8k-replication-v1"
ARMS=("flash","protected","alternating","output-selected")
COMPARISONS=tuple(("output-selected",a) for a in ARMS[:-1])


def read(path):
    return json.loads(path.read_text())


def summarize(work,manifest_path,audit_path,selection_path):
    spec, audit, plan=map(read,(manifest_path,audit_path,selection_path))
    mh,ah,sh=map(digest,(manifest_path,audit_path,selection_path))
    assert spec["protocol"]==PROTOCOL and spec["width"]==8192 and spec["source_audit_sha256"]==ah
    assert plan["protocol"]=="kam-layer-budget-v1"
    rows=spec["questions"]
    assert len(rows)==len({r["id"] for r in rows})==256 and sum(r["anchored_foil"] for r in rows)==128
    labels=[(r["id"],r["family"],i) for r in rows for i in (0,1)]
    profile_path=work/"replication-profile.json"
    profile=read(profile_path)
    gpu=profile["gpu"]
    hashes={profile_path.stem:digest(profile_path)}
    fields=("protocol","gpu","seed","arm","checkpoint_sha256","manifest_sha256","selection_sha256")
    assert tuple(profile[k] for k in fields)==(PROTOCOL,gpu,SEEDS[0],"profile",plan["checkpoints"][str(SEEDS[0])],mh,sh)
    assert set(profile["result"])==set(ARMS)
    values={}
    for arm in ARMS:
        scores=[]
        for seed in SEEDS:
            p=work/f"replication-{seed}-{arm}.json"
            r=read(p)
            assert tuple(r[k] for k in fields)==(PROTOCOL,gpu,seed,arm,plan["checkpoints"][str(seed)],mh,sh)
            hashes[p.stem]=digest(p)
            scores.append(margin_panel(r["result"],labels,exact=True))
        values[arm]=np.stack(scores)

    scores=retrieval_summary(values,rows,COMPARISONS)
    overlaps={item for source in audit.values() for item in source["matches"]["test"]}
    mask=[not overlaps.intersection((*r["support_ids"],r["foil_id"])) for r in rows]
    clean=retrieval_summary({a:v[:,mask] for a,v in values.items()},
             [r for r,keep in zip(rows,mask,strict=True) if keep],COMPARISONS)
    primary=scores["all"]["paired"]["output-selected_minus_flash"]["mirrored"]
    criteria={"gain_at_least_five_points":primary["mean_delta"]>=.05,
              "paired_interval_above_zero":primary["paired_family_bootstrap95_given_seeds"][0]>0,
              "two_positive_seeds":sum(v>0 for v in primary["delta_by_seed"])>=2}
    return {"protocol":PROTOCOL,"gpu":gpu,"manifest_sha256":mh,"source_audit_sha256":ah,"selection_sha256":sh,
            "raw_sha256":hashes,"scores":scores,"clean_example_sensitivity":clean["all"],
            "primary_checks":criteria,"replicated":all(criteria.values()),"timing":timing(profile["result"],15)}


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    for k in ("work","manifest","audit","selection","output"):
        cli.add_argument(k,type=Path)
    a=cli.parse_args()
    write_json(a.output,summarize(a.work,a.manifest,a.audit,a.selection))
