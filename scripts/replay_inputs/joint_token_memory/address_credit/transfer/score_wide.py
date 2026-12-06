"""Evaluate the preselected wider lexical anchor alongside the fresh comparison."""
import argparse
from pathlib import Path

import torch

from prepare import sha_file
from score import DEVICE,load
from score_address import COLUMNS,STEP,aggregate
from train import SEEDS,inputs,read,write


def run(root,seed):
    stage=root/"next_transfer"
    novel=stage/"transfer"
    seal=stage/"SEALED.json"
    summary=read(seal)
    assert summary["auxiliary"]["positive"]
    original=root/"SEALED.json"
    tape=novel/"tape"/"receipt.json"
    bank=novel/"bank"/"receipt.json"
    assert sha_file(tape)==summary["tape"] and sha_file(bank)==summary["bank"]
    assert sha_file(original)==summary["parent"]
    source=read(tape)
    for role in ("book","fr"):
        assert sha_file(novel/"tape"/f"{role}.npz")==source["roles"][role]["sha256"]
    net=load(root,read(original),seed,"wider_lexical")
    result={role:aggregate(net,inputs(novel/"tape",novel/"bank",role,DEVICE)) for role in ("book","fr")}
    out=stage/"scores"/"wider_reference"
    out.mkdir(parents=True,exist_ok=True)
    write(out/f"{seed}-wider_lexical.json",dict(seed=seed,arm="wider_lexical",
        mode="wider_reference",step=STEP,columns=COLUMNS,roles=result,
        seal=sha_file(seal),protocol=sha_file(stage/"WIDE_REFERENCE.md")))


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("root",type=Path)
    p.add_argument("seed",type=int,choices=SEEDS)
    a=p.parse_args()
    torch.use_deterministic_algorithms(True)
    run(a.root,a.seed)
