#!/usr/bin/env python3
"""Evaluate compact evidence selection using the frozen generation fit arms."""
import argparse
from pathlib import Path

import torch

from eval_kam_candidate_free_deletion import BATCH, evaluate
from kam_adapter_preservation import digest
from kam_answer_abstention_fit import RUNS, load_trained
from kam_live_token_factorial import GPU
from kam_math_kl_protocol import write_json
from kam_sparse_adapter_training import ARMS
from prepare_kam_candidate_free_deletion import DECODE_CAP
from prepare_kam_compact_retrieve_read import CHUNKS, MODES, PROTOCOL, WIDTH
from prepare_kam_evidence_loss import read
from prepare_kam_long_sparse import load_locked_tokenizer
from prepare_kam_musique_answerability import CLASSES


@torch.inference_mode()
def run(root,source,work,index,shard,policy=None):
    assert torch.cuda.get_device_name()==GPU
    name,model,stack,attention,fit=load_trained(root,source,work,index)
    tokenizer,lock=load_locked_tokenizer(root)
    folder=work/"compact-retrieve-read"
    fixture=folder/"manifest.json"
    spec=read(fixture)
    assert spec["tokenizer_sha256"]==digest(lock)
    assert (spec["protocol"],spec["width"],spec["decode_cap"],tuple(map(tuple,spec["chunks"])))==(
        PROTOCOL,WIDTH,DECODE_CAP,CHUNKS)
    assert spec["original_native_fixture_sha256"]==digest(work/"native-generation"/"manifest.json")
    expect=[(r["id"],s) for r in spec["cases"] for s in CLASSES]
    first,last=CHUNKS[shard]
    assert (last-first)%BATCH==0
    outcome={}
    for selection in MODES:
        path=folder/f"tokens-{selection}.json"
        assert spec["input_sha256"][selection]==digest(path)
        data=read(path)
        assert [(r["id"],r["status"]) for r in data]==expect
        with attention.installed():
            outcome[selection]={mode:evaluate(model,stack,attention,tokenizer,data[first:last],mode,WIDTH)
                                for mode in ((policy,) if policy else ARMS)}
    identity=fit | {"fit_protocol":fit["protocol"],"protocol":PROTOCOL,
        "test_fixture_sha256":digest(fixture),"width":WIDTH,"shard":shard,"batch":BATCH,"decode_cap":DECODE_CAP}
    suffix=f"-{policy}" if policy else ""
    write_json(work/f"compact-retrieve-read-eval-{name}-{shard}{suffix}.json",identity |
               {"results":outcome,"split_policy":policy})


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for k in ("root","source","work"):
        p.add_argument(k,type=Path)
    p.add_argument("index",type=int,choices=range(len(RUNS)))
    p.add_argument("shard",type=int,choices=range(len(CHUNKS)))
    p.add_argument("--policy",choices=ARMS)
    a=p.parse_args()
    run(a.root,a.source,a.work,a.index,a.shard,a.policy)
