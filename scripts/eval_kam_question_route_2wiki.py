#!/usr/bin/env python3
"""Confirm question-conditioned routing on fresh, independently reserved 2Wiki pairs."""
import argparse
from pathlib import Path

import torch

from eval_kam_route_content_crossover import CrossoverAttention
from kam_adapter_preservation import digest
from kam_direct_route_supervision import RUNS, load_updated
from kam_live_token_factorial import GPU
from kam_math_kl_protocol import write_json
from prepare_kam_evidence_loss import read
from prepare_kam_query_routing_fit import PROTOCOL
from train_kam_question_route import score_routes


@torch.inference_mode()
def evaluate(root, source, work, index):
    assert torch.cuda.get_device_name()==GPU
    folder=work/"question-route-2wiki"
    manifest, prompts = (folder/name for name in ("manifest.json","inputs.json"))
    spec, data = map(read,(manifest,prompts))
    assert spec["protocol"]==PROTOCOL and spec["split"]=="fresh-2wiki"
    assert spec["input_sha256"]==digest(prompts) and len(spec["pairs"])==len(data)==20
    assert spec["native_holdout_sha256"]==digest(work/"question-route-fit"/"native-manifest.json")
    assert spec["source_sha256"]==digest(folder/"twowiki-manifest.json")
    name, settings, trained, model, stack, projection, attention = load_updated(
        root,source,work,index,CrossoverAttention,position_train=True,question_route=True)
    attention.mode="protected"
    with attention.installed():
        coverage=score_routes(model,stack,projection,attention,spec,data)
    write_json(work/f"question-route-2wiki-{name}.json",settings | {"protocol":PROTOCOL,
        "adapter_sha256":trained,"fixture_sha256":digest(manifest),"route_outcomes":coverage})


if __name__=="__main__":
    a=argparse.ArgumentParser(description=__doc__)
    for key in ("root","source","work"):
        a.add_argument(key,type=Path)
    a.add_argument("index",type=int,choices=range(len(RUNS)))
    p=a.parse_args()
    evaluate(p.root,p.source,p.work,p.index)
