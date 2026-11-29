#!/usr/bin/env python3
"""Compare fixed and learned sparse routing after exact token relocation."""
import argparse
from pathlib import Path

import torch

from eval_kam_long_sparse import retrieval_score
from kam_adapter_preservation import digest
from kam_backbone_block_attention import block_attention
from kam_direct_route_supervision import CoverageAttention, LAYERS, OBJECTIVES, RUNS, load_updated
from kam_live_token_factorial import GPU
from kam_math_kl_protocol import write_json
from prepare_kam_direct_route_position import PLACEMENTS, PROTOCOL, SHIFT, WIDTHS
from prepare_kam_evidence_loss import read


class FixedPositionAttention(CoverageAttention):
    def forward(self, module, q, k, v, mask, dropout=0.0, scaling=None, **kwargs):
        if self.mode != "static-pin":
            return super().forward(module,q,k,v,mask,dropout,scaling,**kwargs)
        assert mask is None and not dropout and module.is_causal and q.size(-2)==k.size(-2)
        inspect = self.positives is not None and module.layer_idx in LAYERS
        result = block_attention(q,k,v,scaling,keep_first=True,block_span=self.pin_span,span_from=0,record_routes=inspect)
        if inspect:
            result, routes = result
            choice = routes[..., -1, :]
            assert (choice == self.pin).any(dim=-1).all()
            self.hits[module.layer_idx] = float((choice[...,None] == self.positives).any(dim=(-1,-2)).float().mean())
        return result,None


@torch.inference_mode()
def score_positions(work,keys,model,stack,projection,attention,policies):
    folder=work/"direct-route-position"
    path=folder/"manifest.json"
    fixture=read(path)
    assert fixture["protocol"]==PROTOCOL and fixture["shift_tokens"]==SHIFT
    assert fixture["source_sha256"]==digest(work/"direct-route-holdout"/"twowiki-manifest.json")
    assert fixture["training_annotation_sha256"]==keys["bridge_sha256"]
    attention.pin=fixture["static_block_pin"]
    attention.pin_span=torch.tensor([[attention.pin,attention.pin+1]]*2,device="cuda",dtype=torch.int32)
    results={}
    with attention.installed():
        for width in WIDTHS:
            inputs=folder/f"position-{width}.json"
            frozen=fixture["fixture"][str(width)]
            assert frozen["sha256"]==digest(inputs)
            raw=read(inputs)
            reports={}
            cases=frozen["questions"]
            assert len(cases)==128
            for policy in policies:
                attention.mode=policy
                outcomes={}
                for spot in PLACEMENTS:
                    rows=raw[spot]
                    accuracy, hits=[], []
                    for j,case in enumerate(cases):
                        pair=rows[2*j:2*j+2]
                        assert pair[0]["id"]==pair[1]["id"]==case["id"]
                        attention.hits={}
                        positives=case["bridge_blocks"][spot]
                        assert min(positives)>0 and max(positives)<width//64-2
                        attention.positives=torch.tensor(positives,device="cuda") if policy != "flash" else None
                        accuracy.extend(retrieval_score(model,stack,projection,{"retrieval":pair},context=width))
                        if policy != "flash":
                            assert set(attention.hits)==set(LAYERS)
                            hits.append({"id":case["id"],"fractions":attention.hits})
                        attention.positives=None
                    outcomes[spot]={"retrieval":accuracy,"hits":hits}
                reports[policy]=outcomes
            results[str(width)]=reports
    return {"fixture_sha256":digest(path),"outcomes":results}


def run(root,source,work,index):
    assert torch.cuda.get_device_name() == GPU
    name,keys,adapter,model,stack,projection,attention = load_updated(root,source,work,index,FixedPositionAttention)
    policies=("protected","static-pin") if keys["objective"]==OBJECTIVES[0] else ("protected",)
    scores=score_positions(work,keys,model,stack,projection,attention,policies)
    write_json(work/f"direct-position-eval-{name}.json",keys | {
        "protocol":PROTOCOL,"adapter_sha256":adapter} | scores)


if __name__ == "__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for n in ("root","source","work"):
        p.add_argument(n,type=Path)
    p.add_argument("index",type=int,choices=range(len(RUNS)))
    a=p.parse_args()
    run(a.root,a.source,a.work,a.index)
