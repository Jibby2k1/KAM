#!/usr/bin/env python3
"""Replay fixed-length positioning with mirrored retrieval and paired interactions."""
import argparse
import json
from pathlib import Path

import numpy as np

from kam_adapter_preservation import SEEDS, digest
from kam_math_kl_protocol import write_json
from summarize_kam_distant_ablation import continuous_interval, margin_panel
from summarize_kam_evidence_pins import WIDTHS, archive, retrieval_summary
from summarize_kam_pretrained_endpoint_selection import family_difference

PROTOCOL = "kam-evidence-position-v1"
ARMS = ("flash","protected","tail-256")
PLACEMENTS = ("early","near")


def read(path):
    return json.loads(path.read_text())


def by_cohort(values,cases):
    q = retrieval_summary(values,cases,[(f"{a}-near",f"{a}-early") for a in ARMS])
    linked = np.array([r["anchored_foil"] for r in cases])
    families = np.array([r["family"] for r in cases])
    filters = {"all":np.ones_like(linked),"linked":linked,"unlinked":~linked}
    for cohort, group in q.items():
        keep=filters[cohort]
        group["placement_effect_minus_flash"]={}
        flash_a,flash_b=(values[f"flash-{s}"][:,keep] for s in ("near","early"))
        for arm in ARMS[1:]:
            a,b=(values[f"{arm}-{s}"][:,keep] for s in ("near","early"))
            def correct(m):
                return (m>0).astype(np.int8)
            group["placement_effect_minus_flash"][arm]={
                "signed_margin":continuous_interval((a-b)-(flash_a-flash_b),families[keep]),
                "mirrored":family_difference(correct(a)-correct(b),correct(flash_a)-correct(flash_b),families[keep])}
    return q


def summarize(work, manifest_path, m_path, h_path, prior_path):
    plan = read(manifest_path)
    plan_hash = digest(manifest_path)
    assert plan["protocol"]==PROTOCOL
    prior = archive(prior_path)
    checkpoint = {s:json.loads(prior[f"transfer-{s}-flash"])["checkpoint_sha256"] for s in SEEDS}
    gpu = json.loads(prior[f"transfer-{SEEDS[0]}-flash"])["gpu"]
    fixtures = {"musique":m_path,"hotpot":h_path}
    hashes, outcomes = {},{}
    for arm in ARMS:
        outcomes[arm]=[]
        for seed in SEEDS:
            path=work/f"position-{seed}-{arm}.json"
            row=read(path)
            keys=("protocol","gpu","seed","arm","checkpoint_sha256","manifest_sha256")
            assert tuple(row[k] for k in keys)==(PROTOCOL,gpu,seed,arm,checkpoint[seed],plan_hash)
            hashes[path.stem]=digest(path)
            outcomes[arm].append(row["outcomes"])
    results={}
    for domain, fixture_path in fixtures.items():
        spec=plan["domains"][domain]
        assert spec["source_manifest_sha256"]==digest(fixture_path)
        fixture=read(fixture_path)
        assert plan["tokenizer_sha256"]==fixture["tokenizer_sha256"]
        results[domain]={}
        for width in WIDTHS:
            source=fixture["fixture"][width]["questions"]
            audit=spec["by_width"][width]["placement_audit"]
            labels=[(r["id"],r["family"],i) for r in source for i in (0,1)]
            assert len(audit)==len(labels)==256 and [(r["id"],r["family"],r["expected"]) for r in audit]==labels
            distance={}
            for position in PLACEMENTS:
                spans=np.array([int(width)-r[f"{position}_span_end"] for r in audit])
                assert np.all(spans>0)
                distance[position]={"median":float(np.median(spans)),"q25":float(np.quantile(spans,.25)),
                                    "q75":float(np.quantile(spans,.75))}
            assert all(r["near_span_end"]-r["early_span_end"]>1000 for r in audit)
            values={f"{arm}-{pos}":np.stack([margin_panel(r[domain][width][pos],labels,exact=True)
                    for r in rows]) for arm,rows in outcomes.items() for pos in PLACEMENTS}
            results[domain][width]={"distance_to_choice":distance,"quality":by_cohort(values,source)}
    return {"protocol":PROTOCOL,"gpu":gpu,"manifest_sha256":plan_hash,"raw_sha256":hashes,"results":results}


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    for n in ("work","manifest","musique","hotpot","prior","output"):
        cli.add_argument(n,type=Path)
    a=cli.parse_args()
    write_json(a.output,summarize(a.work,a.manifest,a.musique,a.hotpot,a.prior))
