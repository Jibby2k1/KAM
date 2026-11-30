#!/usr/bin/env python3
"""Decompose the QASPER layout effects by support and changes in abstention."""

import argparse
from pathlib import Path

import numpy as np

from audit_kam_natural_data import digest
from eval_kam_squad_answerability_transfer import article_ci
from kam_math_kl_protocol import write_json
from prepare_kam_qasper_sufficiency import SEEDS, read

PROTOCOL = "kam-qasper-layout-error-decomposition-v1"
ARMS = ("original-32","bm25-32","uniform-32")


def analyze(work, sealed_summary):
    benchmark = read(sealed_summary)
    manifest = work/"qasper-layout-manifest.json"
    spec = read(manifest)
    assert benchmark["manifest_sha256"]==digest(manifest) and benchmark["passes_fidelity"]
    cases=spec["cases"]
    qids=[r["question_id"] for r in cases]
    arms={arm:[] for arm in ARMS}
    for seed in SEEDS:
        cells={arm:[] for arm in ARMS}
        ids=[]
        for shard in range(len(cases)//spec["papers_per_shard"]):
            p=work/f"qasper-layout-{seed}-{shard}.json"
            d=read(p)
            assert benchmark["raw_sha256"][p.stem]==digest(p)
            for batch in d["batches"]:
                ids.extend(batch["question_ids"])
                for arm in ARMS:
                    cells[arm].extend(batch["arms"][arm]["scores"])
        assert ids==qids
        for arm in ARMS:
            arms[arm].append(cells[arm])
    mask=np.array([r["cohort"]!="native_unanswerable" for r in cases])
    papers=np.array([r["paper_id"] for r in cases])[mask]
    results={}
    baseline=arms["original-32"]
    numeric=lambda values,key:np.array([[r[key] for r in seq] for seq in values])[:,mask]
    original_false=numeric(baseline,"abstained")
    for method in ARMS[1:]:
        candidate=arms[method]
        moved=numeric(candidate,"abstained")
        diff=numeric(candidate,"answer_f1")-numeric(baseline,"answer_f1")
        blocks={"both_answer":~original_false&~moved,
                "new_abstention":~original_false&moved,
                "new_answer":original_false&~moved,
                "both_abstain":original_false&moved}
        parts={name:{"count":int(v.sum()),"fraction":float(v.mean()),
                     "contribution_to_overall_f1":float(np.where(v,diff,0).mean())} for name,v in blocks.items()}
        assert abs(sum(x["contribution_to_overall_f1"] for x in parts.values())-diff.mean())<1e-12
        results[method]={"paired_f1_change":article_ci(diff,papers),"baseline_false_abstention":float(original_false.mean()),
            "moved_false_abstention":float(moved.mean()),"conditional_on_output_change":parts}
    return {"protocol":PROTOCOL,"layout_summary_sha256":digest(sealed_summary),"supported_papers":int(mask.sum()),
            "presentations":int(mask.sum())*len(SEEDS),"results":results}


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ("work","summary","output"):
        parser.add_argument(name,type=Path)
    a=parser.parse_args()
    write_json(a.output,analyze(a.work,a.summary))
