#!/usr/bin/env python3
"""Read the same native answer task with a visible-question shortlist overlay."""
import argparse
from pathlib import Path

import torch

from benchmark_kam_sparse_live_read import profile
from eval_kam_evidence_loss_extensions import RUNS,load_checkpoint
from eval_kam_long_sparse import retrieval_score
from eval_kam_pretrained import next_logits
from kam_adapter_preservation import SEEDS,digest
from kam_backbone_block_attention import BUDGET,QUERY_TILE,_read_prefill,block_routes
from kam_live_token_factorial import GPU
from kam_math_kl_protocol import write_json
from kam_query_window_flash import WindowAttention
from kam_route_supervision_protocol import LAYERS
from prepare_kam_blind_block_hybrid import PINS,PLACEMENTS,PROTOCOL,WIDTH
from prepare_kam_evidence_loss import read

MODES=("protected","blind","other_question","annotated","flash")
OVERLAYS=frozenset(MODES[1:4])


def overlay(last,pins):
    slots=torch.arange(last.size(-1),device=last.device)
    targets=pins[:,None,None,:]
    for j in range(PINS):
        value=pins[:,None,j:j+1]
        already=(last==value).any(dim=-1,keepdim=True)
        reserved=(last[...,None]==targets).any(dim=-1)
        writeable=(slots>=2) & (last!=0) & ~reserved
        chosen=torch.where(writeable,slots,-1).amax(dim=-1,keepdim=True)
        last=torch.where((slots==chosen)&~already,value,last)
    return last


class HybridAttention(WindowAttention):
    audit=False

    def forward(self,module,q,k,v,mask,dropout=0.0,scaling=None,**kwargs):
        if module.layer_idx not in LAYERS or self.mode=="flash":
            mode=self.mode
            try:
                self.mode="flash" if mode=="flash" else "protected"
                return super().forward(module,q,k,v,mask,dropout,scaling,**kwargs)
            finally:
                self.mode=mode
        assert mask is None and not dropout and module.is_causal and q.size(-2)==WIDTH
        route=block_routes(q,k,keep_first=True)
        last=route[:,:,-1,:]
        if self.mode in OVERLAYS:
            changed=overlay(last,self.pins)
            if self.audit:
                torch.testing.assert_close(changed[:,:,:2],last[:,:,:2],atol=0,rtol=0)
                assert (changed[...,None]==self.pins[:,None,None,:]).any(dim=-2).all()
                assert ((changed==0).sum(-1)==1).all()
                assert (changed.sort(-1).values.diff(dim=-1)>0).all()
                assert (changed >= 0).all() and (changed<=WIDTH//64-1).all()
            last.copy_(changed)
        if self.audit:
            hits=(last[...,None]==self.gold).any(dim=(-1,-2))
            self.hits[module.layer_idx]=float(hits.float().mean())
        return _read_prefill(q,k,v,route,scaling,None,None,1),None


def build_pins(case,mode):
    chosen=case[mode]
    assert len(set(chosen))==PINS and all(0<b<WIDTH//64-2 for b in chosen)
    return torch.tensor([chosen,chosen],device="cuda",dtype=torch.int32)


@torch.inference_mode()
def run(root,source,work,index):
    assert torch.cuda.get_device_name()==GPU
    seed,placement=tuple((s,v) for s in SEEDS for v in PLACEMENTS)[index]
    i=RUNS.index((seed,"evidence"))
    name,info,model,stack,projection,_=load_checkpoint(root,source,work,i)
    attention=HybridAttention(model)
    plan,manifest=work/"blind-block-hybrid-plan.json",work/"musique-route-transfer"/"manifest.json"
    case_list=read(plan)
    spec=read(manifest)
    paths=work/"musique-route-transfer"/"inputs.json"
    assert case_list["cpu_gate"] and case_list["protocol"]==PROTOCOL
    assert (case_list["source_sha256"],case_list["n_pins"],case_list["width"])==(digest(manifest),PINS,WIDTH)
    assert spec["inputs_sha256"]==digest(paths)
    inputs=read(paths)[placement]
    expected=case_list["placements"][placement]["cases"]
    references=work/f"mu-lexical-eval-{name}.json"
    old=read(references)
    assert old["fixture_sha256"]==spec["parent_fixture_sha256"] and old["adapter_sha256"]==info["adapter_sha256"]
    prior={arm:{(r["id"],r["expected"]):r["margin"] for r in old["outcomes"][str(WIDTH)][arm]["original"]}
           for arm in ("flash","protected")}
    records=[]
    with attention.installed():
        attention.audit=True
        for j,(case,row) in enumerate(zip(expected,spec["questions"],strict=True)):
            pair=inputs[2*j:2*j+2]
            assert [(r["id"],r["family"],r["expected"]) for r in pair]==[(case["id"],case["family"],x) for x in (0,1)]
            assert case["id"]==row["id"] and case["gold_blocks"]==row["bridge_blocks"][placement]
            attention.gold=torch.tensor(case["gold_blocks"],device="cuda",dtype=torch.int32)
            output={}
            for arm in MODES:
                attention.mode=arm
                attention.hits={}
                if arm in OVERLAYS:
                    attention.pins=build_pins(case,arm)
                logits=retrieval_score(model,stack,projection,{"retrieval":pair},context=WIDTH)
                assert set(attention.hits)==(set(LAYERS) if arm!="flash" else set())
                if placement=="early" and arm in prior:
                    assert [r["margin"] for r in logits]==[prior[arm][case["id"],i] for i in (0,1)]
                output[arm]={"margins":[r["margin"] for r in logits],"bridge_hits":attention.hits}
            records.append({"id":case["id"],"family":case["family"],"linked":case["linked"],"outcomes":output})
        attention.audit=False
        timing_case=expected[0]
        tokens=torch.tensor([r["ids"] for r in inputs[:2]],device="cuda")
        mask=torch.ones_like(tokens,dtype=torch.bool)
        options={arm:build_pins(timing_case,arm) for arm in OVERLAYS}

        def timed(arm):
            attention.mode=arm
            if arm in options:
                attention.pins=options[arm]
            return next_logits(model,stack,tokens,mask,projection=projection)[0]

        timings=profile({key:lambda key=key:timed(key) for key in MODES},repeats=15)
    write_json(work/f"blind-block-hybrid-{seed}-{placement}.json",info | {"protocol":PROTOCOL,"placement":placement,
        "plan_sha256":digest(plan),"source_sha256":digest(manifest),"early_reference_sha256":digest(references),
        "outcomes":records,"timing":timings})


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for key in ("root","source","work"):
        p.add_argument(key,type=Path)
    p.add_argument("index",type=int,choices=range(len(SEEDS)*len(PLACEMENTS)))
    a=p.parse_args()
    run(a.root,a.source,a.work,a.index)
