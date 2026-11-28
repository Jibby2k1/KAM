#!/usr/bin/env python3
"""Replay matched sparse-adaptation runs and the train-by-runtime interaction."""
import argparse
import json
from pathlib import Path

import numpy as np

from kam_adapter_preservation import SEEDS, digest
from kam_math_kl_protocol import write_json
from prepare_kam_sparse_adaptation import PROTOCOL, STEPS
from summarize_kam_block_shortlist import quality, rates, score_matrix
from summarize_kam_distant_ablation import continuous_interval, margin_panel
from summarize_kam_evidence_pins import WIDTHS, archive, retrieval_summary
from summarize_kam_live_token_factorial import estimate
from summarize_kam_pretrained_endpoint_selection import family_difference

RUNTIMES = ("flash","protected")
INITIAL = tuple("initial_"+mode for mode in RUNTIMES)
KEYS = INITIAL + tuple(f"{fit}-trained_{test}" for fit in RUNTIMES for test in RUNTIMES)
INTERACTION = ("protected-trained_protected","flash-trained_protected","protected-trained_flash","flash-trained_flash")
COMPARISONS = tuple((f"{fit}-trained_{eval_kind}",f"initial_{eval_kind}") for fit in RUNTIMES for eval_kind in RUNTIMES)
COMPARISONS += ((INTERACTION[0],INTERACTION[1]),(INTERACTION[2],INTERACTION[3]))


def read(path):
    return json.loads(path.read_text())


def summarize(work, fit_path, m_path, h_path, m_prior, h_prior):
    train,m,h=map(read,(fit_path,m_path,h_path))
    fit_sha,m_sha,h_sha=map(digest,(fit_path,m_path,h_path))
    assert (train["protocol"],train["steps"],train["width"])==(PROTOCOL,STEPS,4096)
    assert set(r["id"] for r in train["books"]).isdisjoint(r["id"] for r in m["pg19"])
    assert set(r["source_sha256"] for r in train["books"]).isdisjoint(r["source_sha256"] for r in m["pg19"])
    older, hot=map(archive,(m_prior,h_prior))
    checkpoints={s:json.loads(older[f"transfer-{s}-flash"]) for s in SEEDS}
    gpu=checkpoints[SEEDS[0]]["gpu"]
    hashes, proofs = {}, {}
    panels={a:[] for a in KEYS}
    timings={fit:[] for fit in RUNTIMES}
    for seed in SEEDS:
        check=checkpoints[seed]["checkpoint_sha256"]
        teacher_path=work/f"sparse-teacher-{seed}.json"
        teacher=read(teacher_path)
        hashes[teacher_path.stem]=digest(teacher_path)
        id_keys=("protocol","seed","gpu","source_checkpoint_sha256","training_manifest_sha256")
        assert tuple(teacher[k] for k in id_keys)==(PROTOCOL,seed,gpu,check,fit_sha)
        assert teacher["shape"]==[STEPS,16,4096]
        proofs[seed]={k:teacher[k] for k in ("exposure_sha256","initial_adapter_sha256","parameters","sha256")}
        for kind in RUNTIMES:
            a,b=(json.loads(src[f"{p}-{seed}-{kind}"]) for src,p in ((older,"transfer"),(hot,"hotpot")))
            assert a["transfer_manifest_sha256"]==m_sha and b["hotpot_manifest_sha256"]==h_sha
            assert (a["seed"],a["gpu"],a["checkpoint_sha256"])==(b["seed"],b["gpu"],b["checkpoint_sha256"])==(seed,gpu,check)
            panels[f"initial_{kind}"].append({w:a["outcomes"][w] | {"hotpot":b["outcomes"][w]} for w in WIDTHS})

        for arm in RUNTIMES:
            train_path,eval_path=(work/f"sparse-{stage}-{seed}-{arm}.json" for stage in ("train","eval"))
            tr,ev=map(read,(train_path,eval_path))
            hashes[train_path.stem],hashes[eval_path.stem]=map(digest,(train_path,eval_path))
            assert all(tuple(x[k] for k in id_keys)==(PROTOCOL,seed,gpu,check,fit_sha) for x in (tr,ev))
            for row in (tr,ev):
                assert row["training_arm"]==arm and row["teacher_sha256"]==teacher["sha256"]
                assert all(row[k]==teacher[k] for k in ("exposure_sha256","initial_adapter_sha256",
                                                      "parameters","training_width","steps","tail_targets","kl_stride"))
                assert (row["kl"],row["peak_lr"])==(.5,8e-5)
            assert tr["history"][-1]["step"]==STEPS and tr["train_tokens"]==STEPS*4096
            assert tr["adapter_sha256"]==ev["updated_adapter_sha256"]
            assert ev["musique_manifest_sha256"]==m_sha and ev["hotpot_manifest_sha256"]==h_sha
            elapsed=tr["history"][-1]["seconds"]
            assert elapsed>0
            timings[arm].append({"seed":seed,"seconds":elapsed,"tokens_per_second":tr["train_tokens"]/elapsed,
                                 "peak_allocated_bytes":tr["peak_allocated_bytes"]})
            for runtime in RUNTIMES:
                panels[f"{arm}-trained_{runtime}"].append({w:ev["outcomes"][w][runtime] for w in WIDTHS})

    by_width={}
    books=[r["id"] for r in m["pg19"]]
    for width in WIDTHS:
        mu,ho=(x["fixture"][width]["questions"] for x in (m,h))
        labels=[[(r["id"],r["family"],i) for r in rr for i in (0,1)] for rr in (mu,ho)]
        lang={a:quality([score_matrix(d[width],books,labels[0],windows=1) for d in arr]) for a,arr in panels.items()}
        nll={a:p["nll"] for a,p in lang.items()}
        nll_interaction=estimate((nll[INTERACTION[0]]-nll[INTERACTION[1]])-(nll[INTERACTION[2]]-nll[INTERACTION[3]]))
        retrieval={}
        for name, key, gold, cases in (("musique","retrieval",labels[0],mu),("hotpot","hotpot",labels[1],ho)):
            series={a:np.stack([margin_panel(d[width][key],gold,exact=True) for d in arr]) for a,arr in panels.items()}
            retrieval[name]=retrieval_summary(series,cases,COMPARISONS,interaction=INTERACTION)
        by_width[width] = {"language":{a:rates(row)["perplexity"] for a,row in lang.items()},
            "paired_nll":{f"{a}_minus_{b}":estimate(nll[a]-nll[b]) for a,b in COMPARISONS},
            "nll_fit_runtime_interaction":nll_interaction,"retrieval":retrieval}
    return {"protocol":PROTOCOL,"gpu":gpu,"train_manifest_sha256":fit_sha,"fixture_hashes":{"musique":m_sha,"hotpot":h_sha},
            "raw_sha256":hashes,"pair_identity":proofs,"training":timings,"outcomes":by_width}


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    for k in ("work","training","musique","hotpot","musique_prior","hotpot_prior","output"):
        cli.add_argument(k,type=Path)
    a=cli.parse_args()
    write_json(a.output,summarize(a.work,a.training,a.musique,a.hotpot,a.musique_prior,a.hotpot_prior))
