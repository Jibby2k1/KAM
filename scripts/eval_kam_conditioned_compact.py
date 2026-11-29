#!/usr/bin/env python3
"""Evaluate the locked conditioned route with fixed protected checkpoints."""
import argparse
from pathlib import Path

import torch

from eval_kam_candidate_free_deletion import BATCH, evaluate
from kam_adapter_preservation import digest
from kam_answer_abstention_fit import RUNS, load_trained
from kam_live_token_factorial import GPU
from kam_math_kl_protocol import write_json
from prepare_kam_candidate_free_deletion import DECODE_CAP
from prepare_kam_compact_retrieve_read import CHUNKS, WIDTH
from prepare_kam_conditioned_compact import DIRECTORY, MODE, PROTOCOL
from prepare_kam_evidence_loss import read
from prepare_kam_long_sparse import load_locked_tokenizer

OBJECTIVE="answer_and_abstention"
READER="protected"


@torch.inference_mode()
def run(root,source,work,index,shard):
    assert torch.cuda.get_device_name()==GPU and RUNS[index][1]==OBJECTIVE
    name,model,stack,attention,keys=load_trained(root,source,work,index)
    tok,lock=load_locked_tokenizer(root)
    fixture=work/DIRECTORY/"manifest.json"
    spec=read(fixture)
    assert (spec["protocol"],spec["decode_cap"],spec["width"])==(PROTOCOL,DECODE_CAP,WIDTH)
    assert spec["tokenizer_sha256"]==digest(lock)
    assert tuple(map(tuple,spec["chunks"]))==CHUNKS
    assert spec["unconditioned_1k_sha256"]==digest(work/"compact-retrieve-read"/"manifest.json")
    assert spec["cpu_conditioned_sha256"]==digest(work/"conditioned-native-retrieval.json")
    tokens=fixture.with_name(f"tokens-{MODE}.json")
    assert spec["input_sha256"]=={MODE:digest(tokens)}
    samples=read(tokens)
    assert [(r["id"],r["status"]) for r in samples]==[(r["id"],s) for r in spec["cases"] for s in ("present","missing")]
    first,last=CHUNKS[shard]
    assert (last-first)%BATCH==0
    with attention.installed():
        stats=evaluate(model,stack,attention,tok,samples[first:last],READER,WIDTH)
    write_json(work/f"conditioned-compact-eval-{name}-{shard}.json",
               keys | {"protocol":PROTOCOL,"fit_protocol":keys["protocol"],"test_fixture_sha256":digest(fixture),
                "width":WIDTH,"decode_cap":DECODE_CAP,"batch":BATCH,"reader":READER,"shard":shard,"results":stats})


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for n in ("root","source","work"):
        p.add_argument(n,type=Path)
    p.add_argument("index",type=int,choices=[i for i,r in enumerate(RUNS) if r[1]==OBJECTIVE])
    p.add_argument("shard",type=int,choices=range(len(CHUNKS)))
    a=p.parse_args()
    run(a.root,a.source,a.work,a.index,a.shard)
