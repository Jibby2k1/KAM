#!/usr/bin/env python3
"""Replay matched hybrid shortlist accuracy, evidence hits, and timing."""
import argparse
from pathlib import Path

import numpy as np

from kam_adapter_preservation import SEEDS,digest
from kam_math_kl_protocol import write_json
from kam_paired_evidence_metrics import continuous_interval
from kam_route_supervision_protocol import LAYERS
from prepare_kam_evidence_loss import read

PROTOCOL="kam-blind-lexical-block-hybrid-v1"
PLACEMENTS=("early","far")
MODES=("protected","blind","other_question","annotated","flash")


def summarize(work):
    plan=work/"blind-block-hybrid-plan.json"
    manifest=work/"musique-route-transfer"/"manifest.json"
    frozen=read(plan)
    assert frozen["protocol"]==PROTOCOL and frozen["cpu_gate"] and frozen["source_sha256"]==digest(manifest)
    hashes,summary={},{}
    for layout in PLACEMENTS:
        cases=frozen["placements"][layout]["cases"]
        source_ids=[(r["id"],r["family"],r["linked"]) for r in cases]
        family=np.asarray([r["family"] for r in cases])
        link=np.asarray([r["linked"] for r in cases])
        assert len(cases)==64 and int(link.sum())==32
        raw=[]
        for seed in SEEDS:
            path=work/f"blind-block-hybrid-{seed}-{layout}.json"
            item=read(path)
            assert (item["seed"], item["protocol"], item["placement"], item["plan_sha256"],
                    item["source_sha256"], item["objective"])==(seed,PROTOCOL,layout,digest(plan),digest(manifest),"evidence")
            ref=work/f"mu-lexical-eval-{seed}-protected-evidence.json"
            assert item["early_reference_sha256"]==digest(ref) and item["adapter_sha256"]==read(ref)["adapter_sha256"]
            assert [(r["id"],r["family"],r["linked"]) for r in item["outcomes"]]==source_ids
            hashes[path.stem]=digest(path)
            raw.append(item)
        accuracy,margin,coverage,timing={},{},{},{}
        for mode in MODES:
            cells=[[r["outcomes"][mode] for r in task["outcomes"]] for task in raw]
            scores=np.asarray([[r["margins"] for r in rows] for rows in cells])
            assert scores.shape==(3,64,2) and np.isfinite(scores).all()
            margin[mode]=scores[:,:,1]-scores[:,:,0]
            accuracy[mode]=margin[mode]>0
            if mode!="flash":
                coverage[mode]=np.asarray([[[cell["bridge_hits"][str(l)] for l in LAYERS] for cell in rows] for rows in cells])
                assert np.isfinite(coverage[mode]).all()
            times=[task["timing"][mode] for task in raw]
            assert all(len(t["wall_ms"])==len(t["cuda_ms"])==15 for t in times)
            timing[mode]=[{"wall_ms":np.quantile(t["wall_ms"],[.5,.95]).tolist(),
                           "cuda_ms":np.quantile(t["cuda_ms"],[.5,.95]).tolist(),
                           "incremental_allocated_bytes":t["incremental_allocated_bytes"]} for t in times]
        results={}
        for name,keep in {"all":np.ones(64,dtype=bool),"linked":link,"unlinked":~link}.items():
            metrics={}
            for mode in MODES:
                score=accuracy[mode][:,keep].astype(float)
                values={"mirrored":float(score.mean()),"by_seed":score.mean(1).tolist(),
                        "acc_vs_default":continuous_interval(score-accuracy["protected"][:,keep],family[keep]),
                        "margin_vs_default":continuous_interval(margin[mode][:,keep]-margin["protected"][:,keep],family[keep])}
                if mode!="flash":
                    cov=coverage[mode][:,keep].mean(axis=-1)
                    values |= {"bridge_hit":float(cov.mean()),"coverage_vs_default":
                               continuous_interval(cov-coverage["protected"][:,keep].mean(axis=-1),family[keep])}
                metrics[mode]=values
            results[name]=metrics
        summary[layout]={"cohorts":results,"timing":timing}
    primary=summary["far"]["cohorts"]["all"]["blind"]["acc_vs_default"]
    passed=(primary["mean_delta"]>=.05 and primary["paired_family_bootstrap95_given_seeds"][0]>0
            and sum(x>0 for x in primary["by_seed"])>=2)
    return {"protocol":PROTOCOL,"raw_sha256":hashes,"performance_gate":passed,"results":summary}


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("work",type=Path)
    p.add_argument("output",type=Path)
    a=p.parse_args()
    write_json(a.output,summarize(a.work))
