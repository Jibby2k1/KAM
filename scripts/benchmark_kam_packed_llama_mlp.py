#!/usr/bin/env python3
"""Compare frozen Llama's separate and packed gate/up projections."""
import argparse
from contextlib import contextmanager
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F

from benchmark_kam_causal_proxy_tiles import SHAPES
from benchmark_kam_sparse_kernel_tuning import TunedAttention, read, select
from benchmark_kam_sparse_live_read import profile
from eval_kam_backbone_shortlist import load
from eval_kam_pretrained import next_logits
from kam_adapter_preservation import SEEDS, digest
from kam_live_token_factorial import GPU
from kam_math_kl_protocol import write_json

PROTOCOL="kam-packed-llama-mlp-v1"
POLICIES=("flash","tuned")
MODES=("separate","packed")


class PackedProjections:
    def __init__(self,model):
        self.active=False
        self.modules=[]
        for parent in model.model.layers:
            layer=parent.mlp
            separate=layer.forward
            gate,up=layer.gate_proj,layer.up_proj
            assert gate.bias is None and up.bias is None and gate.weight.shape==up.weight.shape
            assert gate.weight.dtype==up.weight.dtype==torch.bfloat16
            assert not gate.weight.requires_grad and not up.weight.requires_grad
            packed=torch.cat((gate.weight,up.weight),dim=0)
            left,right=packed.chunk(2,dim=0)
            assert torch.equal(left,gate.weight) and torch.equal(right,up.weight)
            gate.weight=nn.Parameter(left,requires_grad=False)
            up.weight=nn.Parameter(right,requires_grad=False)
            assert all(w.untyped_storage().data_ptr()==packed.untyped_storage().data_ptr() for w in (gate.weight,up.weight))
            assert gate.weight.is_contiguous() and up.weight.is_contiguous()
            self.modules.append((layer,separate,packed))

    @contextmanager
    def installed(self):
        for layer,separate,packed in self.modules:
            def forward(x,layer=layer,separate=separate,packed=packed):
                if not self.active:
                    return separate(x)
                gate,up=F.linear(x,packed).chunk(2,dim=-1)
                return layer.down_proj(layer.act_fn(gate)*up)
            layer.forward=forward
        try:
            yield
        finally:
            for layer,separate,_ in self.modules:
                layer.forward=separate


@torch.inference_mode()
def run(root,source,work,index):
    batch,width=SHAPES[index]
    shape=f"{batch}x{width}"
    seed=SEEDS[0]
    schedule_path=work/"sparse-kernel-calibration.json"
    schedule=read(schedule_path)
    config=select(schedule["records"][shape]["trials"])
    assert config==schedule["selected"][shape]
    model,stack,projection,_,checkpoint,attention=load(root,source,work,seed,TunedAttention)
    attention.config=config
    original_alloc=torch.cuda.memory_allocated()
    projections=PackedProjections(model)
    torch.cuda.synchronize()
    aliased_alloc=torch.cuda.memory_allocated()
    fixture_path,input_path=work/"transfer-manifest.json",work/f"transfer-{width}.json"
    fixture=read(fixture_path)
    assert fixture["fixture"][str(width)]["sha256"]==digest(input_path)
    data=read(input_path)

    def action(policy,mlp,tokens):
        attention.mode=policy
        projections.active=mlp=="packed"
        return next_logits(model,stack,tokens,torch.ones_like(tokens,dtype=torch.bool),projection=projection)[0]

    outcomes={}
    with attention.installed(),projections.installed():
        for attention_policy in POLICIES:
            parity={}
            identical=0
            for start in range(0,8,batch):
                tokens=torch.tensor([r["ids"] for r in data["retrieval"][start:start+batch]],device="cuda")
                a,b=[action(attention_policy,m,tokens) for m in MODES]
                parity[str(start)]={"all_logits_equal":torch.equal(a,b),"values":a.numel(),
                                    "max_abs_delta":float((a-b).abs().max())}
                identical+=int((a==b).sum())
            profile_results=None
            if all(r["all_logits_equal"] for r in parity.values()):
                tokens=torch.tensor([book["windows"][0][:-1] for book in data["pg19"][:batch]],device="cuda")
                profile_results=profile({m:lambda m=m:action(attention_policy,m,tokens) for m in MODES},repeats=15)
            outcomes[attention_policy]={"parity":parity,"exact_values":identical,"timing":profile_results}
    write_json(work/f"packed-mlp-{shape}.json",{"protocol":PROTOCOL,"gpu":GPU,"shape":shape,"seed":seed,
        "checkpoint_sha256":checkpoint,"fixture_sha256":digest(fixture_path),"attention_config":config,
        "selection_sha256":digest(schedule_path),"resident_allocated_before":original_alloc,
        "resident_allocated_packed":aliased_alloc,"results":outcomes})


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    for name in ("root","source","work"):
        cli.add_argument(name,type=Path)
    cli.add_argument("index",type=int,choices=range(len(SHAPES)))
    a=cli.parse_args()
    run(a.root,a.source,a.work,a.index)
