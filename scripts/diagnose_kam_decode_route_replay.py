#!/usr/bin/env python3
"""Measure the contribution of hard route changes to cached decoding discrepancies."""
import argparse
from pathlib import Path

import torch

from benchmark_kam_full_cached_decode import CachedBackbone, ExtendedProtected, Session, diff
from diagnose_kam_cached_decode import BATCH, GROUPS, START, STEPS, WIDTH
from eval_kam_evidence_loss_extensions import RUNS, load_checkpoint
from kam_adapter_preservation import SEEDS, digest
from kam_backbone_block_attention import QUERY_TILE, block_attention
from kam_live_token_factorial import GPU
from kam_math_kl_protocol import write_json
from kam_pretrained_adapters import mixed_precision
from kam_query_window_flash import WindowAttention
from prepare_kam_evidence_loss import read

PROTOCOL = "kam-decode-reference-route-replay-v1"
INTERVENTIONS = ("real", "reference")


class RouteCapture(WindowAttention):
    def __init__(self,model):
        super().__init__(model)
        self.table={}

    def forward(self,module,q,k,v,mask,dropout=0.,scaling=None,**kwargs):
        assert mask is None and not dropout and module.is_causal
        output,routes=block_attention(q,k,v,scaling,keep_first=True,record_routes=True)
        self.table[module.layer_idx]=routes[:,:,START//QUERY_TILE:].clone()
        return output,None


class ReplayedCache(ExtendedProtected):
    def __init__(self,q,k,v,capacity,table):
        self.reference = table
        super().__init__(q,k,v,capacity)

    def refresh(self,q,start):
        if start>=START:
            tile=start//QUERY_TILE
            self.routes[:,:,tile].copy_(self.reference[:,:,tile-START//QUERY_TILE])
        else:
            super().refresh(q,start)


class ReplayBackbone(CachedBackbone):
    def __init__(self,model,capacity,table):
        super().__init__(model,capacity)
        self.table=table

    def forward(self,module,q,k,v,mask,dropout=0.,scaling=None,**kwargs):
        assert self.mode=="protected" and mask is None and not dropout and module.is_causal
        if self.position is None:
            layer=module.layer_idx
            assert layer not in self.cache
            self.cache[layer]=ReplayedCache(q,k,v,self.capacity,self.table[layer])
            return WindowAttention.forward(self,module,q,k,v,mask,dropout,scaling,**kwargs)
        return super().forward(module,q,k,v,mask,dropout,scaling,**kwargs)


def trace(model,stack,tokens,index,archived):
    capture=RouteCapture(model)
    positions=torch.arange(WIDTH,device="cuda").unsqueeze(0)
    result={}
    with capture.installed():
        stack.context(None,False)
        hidden=model.model(input_ids=tokens,position_ids=positions,use_cache=False).last_hidden_state
    assert len(capture.table)==32
    expected=torch.stack([model.lm_head(hidden[:,i:i+1])[:,0].float() for i in range(START-1,WIDTH)],dim=1)
    del hidden
    token=expected.argmax(-1)
    top=expected.topk(2,dim=-1).values
    for start in (START,START+11):
        options={}
        checks={}
        for mode in INTERVENTIONS:
            session=Session(model,stack,WIDTH)
            if mode=="reference":
                session.backbone=ReplayBackbone(model,WIDTH,capture.table)
            with session.installed():
                prefix,cache=session.prefill("protected",tokens,start)
                decoded=session.decode("protected",tokens,cache,start,WIDTH,audit=True)
            logits=torch.cat((prefix[:,None],decoded),dim=1)
            options[mode]=logits.argmax(-1)
            checks[mode]=diff(expected[:,start-START:],logits)
            session.clear()
            del cache,session
        assert all(checks["real"][k]==archived[index][int(start!=START)][k]
                   for k in ("matched_tokens","confident_disagreements"))
        correct=token[:,start-START:]
        old=options["real"]==correct
        new=options["reference"]==correct
        confident=(top[:,start-START:,0]-top[:,start-START:,1])>=.25
        result[str(start)]=checks | {
            "fixed_decisions":int((~old & new).sum()),
            "introduced_disagreements":int((old & ~new).sum()),
            "fixed_confident":int((~old & new & confident).sum()),
            "introduced_confident":int((old & ~new & confident).sum()),
        }
    return result


@torch.inference_mode()
def run(root,source,work,index):
    assert torch.cuda.get_device_name()==GPU
    fixture=work/f"transfer-{WIDTH}.json"
    manifest=work/"transfer-manifest.json"
    assert read(manifest)["fixture"][str(WIDTH)]["sha256"]==digest(fixture)
    baseline=work/"full-cached-decode-4x8192.json"
    attribution=work/f"decode-layer-attribution-{index}.json"
    archived=read(baseline)
    assert read(attribution)["parent_result_sha256"]==digest(baseline)
    assert archived["shape"]==[BATCH,WIDTH] and archived["fixture_sha256"]==digest(manifest)
    _,meta,model,stack,_,_=load_checkpoint(root,source,work,RUNS.index((SEEDS[0],"evidence")))
    assert archived["adapter_sha256"]==meta["adapter_sha256"]
    data=read(fixture)["retrieval"][:BATCH*GROUPS]
    tokens=torch.tensor([r["ids"] for r in data[index*BATCH:(index+1)*BATCH]],device="cuda")
    with mixed_precision():
        result=trace(model,stack,tokens,index,archived["results"]["checks"]["protected"])
    write_json(work/f"decode-route-replay-{index}.json",meta | {
        "protocol":PROTOCOL,"shape":[BATCH,WIDTH],"steps":STEPS,"probe_group":index,"results":result,
        "full_decode_sha256":digest(baseline),"attribution_sha256":digest(attribution),
        "source_sha256":digest(Path(__file__)),
    })


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for n in ("root","source","work"):
        p.add_argument(n,type=Path)
    p.add_argument("index",type=int,choices=range(GROUPS))
    a=p.parse_args()
    run(a.root,a.source,a.work,a.index)
