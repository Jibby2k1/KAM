#!/usr/bin/env python3
"""Fit or evaluate the matched exact-deletion loss factorial."""
import argparse
from pathlib import Path

import torch

from eval_kam_long_sparse import language_score
from eval_kam_sufficiency_readout_precision import evaluate_panel
from kam_adapter_preservation import digest
from kam_live_token_factorial import GPU
from kam_math_kl_protocol import write_json
from kam_native_sufficiency_fit import PAIR_RUNS, fixtures, load_fitted, train
from prepare_kam_evidence_loss import read
from prepare_kam_musique_answerability import CLASSES
from prepare_kam_musique_oracle_answerability import LAYOUTS
from prepare_kam_paired_sufficiency_fit import PROTOCOL


@torch.inference_mode()
def evaluate(root, source, work, index):
    torch.set_float32_matmul_precision("highest")
    fit_folder=work/"paired-sufficiency-fit"
    filepath, gate=fit_folder/"manifest.json", fit_folder/"eligibility.json"
    prepared = read(filepath)
    native, target_inputs, native_hash, _ = fixtures(work,"test")
    name, settings, fit, receipt, model, stack, projection, attention=load_fitted(
        root,source,work,index,digest(gate),paired=True)
    assert fit["protocol"]==PROTOCOL and fit["fit_fixture_sha256"]==digest(filepath)
    folder=work/"musique-oracle-answerability"
    exact=folder/"manifest.json"
    source_data=read(exact)
    assert prepared["native_test_sha256"]==native_hash and prepared["exact_holdout_sha256"]==digest(exact)
    for key in ("id","family"):
        fit_ids={r[key] for r in prepared["cases"]}
        assert fit_ids.isdisjoint({r[key] for r in native+source_data["cases"]})
    expected=[(r["id"]+"@"+label,r["family"],o) for r in source_data["cases"] for label in CLASSES for o in (0,1)]
    exact_data={}
    for layout in LAYOUTS:
        path=folder/f"answerability-{layout}.json"
        assert digest(path)==source_data["input_sha256"][layout]
        exact_data[layout]=read(path)
        assert [(r["id"],r["family"],r["expected"]) for r in exact_data[layout]]==expected
    manifest=work/"transfer-manifest.json"
    prose={}
    for width in target_inputs:
        path=work/f"transfer-{width}.json"
        assert read(manifest)["fixture"][str(width)]["sha256"]==digest(path)
        prose[width]=read(path)
    outcomes={}
    with attention.installed():
        for policy in ("protected","flash"):
            attention.mode=policy
            outcomes[policy]={
                "native":{str(w):evaluate_panel(model,stack,projection,p,w) for w,p in target_inputs.items()},
                "exact":{l:evaluate_panel(model,stack,projection,p,LAYOUTS[l]) for l,p in exact_data.items()},
                "pg19":{str(w):language_score(model,stack,p,context=w) for w,p in prose.items()}}
    write_json(work/f"paired-sufficiency-eval-{name}.json",settings | {"protocol":PROTOCOL,
        "adapter_sha256":fit["adapter_sha256"],"fit_receipt_sha256":digest(receipt),
        "native_sha256":native_hash,"exact_sha256":digest(exact),"language_sha256":digest(manifest),"outcomes":outcomes})


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for key in ("root","source","work"):
        p.add_argument(key,type=Path)
    p.add_argument("mode",choices=("pilot","train","evaluate"))
    p.add_argument("index",type=int,choices=range(len(PAIR_RUNS)))
    a=p.parse_args()
    assert torch.cuda.get_device_name()==GPU
    if a.mode=="evaluate":
        evaluate(a.root,a.source,a.work,a.index)
    else:
        assert a.mode!="pilot" or a.index<3
        train(a.root,a.source,a.work,a.index,pilot=a.mode=="pilot",paired=True)
