#!/usr/bin/env python3
"""Measure the attention mass affected by route switches with fixed projected tensors."""
import argparse
from pathlib import Path

import torch

from benchmark_kam_full_cached_decode import Session, diff
from diagnose_kam_cached_decode import BATCH, GROUPS, START, WIDTH
from eval_kam_evidence_loss_extensions import RUNS, load_checkpoint
from kam_adapter_preservation import SEEDS, digest
from kam_backbone_block_attention import BLOCK, QUERY_TILE, block_attention
from kam_live_token_factorial import GPU
from kam_math_kl_protocol import write_json
from kam_pretrained_adapters import mixed_precision
from kam_query_window_flash import WindowAttention
from prepare_kam_evidence_loss import read

PROTOCOL = "kam-decode-only-support-overlap-v1"


class Inputs(WindowAttention):
    def __init__(self,model):
        super().__init__(model)
        self.tensors={}

    def forward(self,module,q,k,v,mask,dropout=0.,scaling=None,**kwargs):
        assert mask is None and not dropout and module.is_causal
        output,routes=block_attention(q,k,v,scaling,keep_first=True,record_routes=True)
        self.tensors[module.layer_idx] = (q[:,:,START:].clone(), k, v, routes[:,:,START//QUERY_TILE:].clone())
        return output,None


def compare(layer,new_routes):
    q,k,v,old_routes=layer
    assert old_routes.shape==new_routes.shape
    changed=(old_routes.sort().values!=new_routes.sort().values).any(dim=-1)
    ids=changed.nonzero()
    coverage=[]
    width=old_routes.size(2)*QUERY_TILE
    assert width==q.size(2)==WIDTH-START
    for chunk in ids.split(16):
        if not chunk.numel():
            continue
        b,h,t=chunk.unbind(-1)
        kv=h//(q.size(1)//k.size(1))
        old=old_routes[b,h,t]
        new=new_routes[b,h,t]
        columns=torch.arange(BLOCK,device=q.device)
        rows=t[:,None]*QUERY_TILE+torch.arange(QUERY_TILE,device=q.device)
        query=q[b[:,None],h[:,None],rows].double()

        def gather(blocks):
            indices=(blocks[:,:,None]*BLOCK+columns).flatten(1).long()
            admissible=indices[:,None,:]<=START+rows[:,:,None]
            keys=k[b[:,None],kv[:,None],indices].double()
            value=v[b[:,None],kv[:,None],indices].double()
            scores=(query @ keys.transpose(1,2))*(q.size(-1)**-.5)
            return scores.masked_fill(~admissible,-torch.inf),value,admissible

        reference_score,reference_value,reference_valid=gather(old)
        alternate_score,alternate_value,alternate_valid=gather(new)
        pivot=torch.maximum(reference_score.amax(-1),alternate_score.amax(-1))[:,:,None]
        a,bw=(reference_score-pivot).exp(),(alternate_score-pivot).exp()
        a_mass,b_mass=a.sum(-1),bw.sum(-1)
        common=(old[:,:,None]==new[:,None,:]).any(-1)
        overlap=(a*common.repeat_interleave(BLOCK,dim=-1)[:,None]).sum(-1)
        tv=(1.-overlap/torch.maximum(a_mass,b_mass)).clamp(0.,1.)
        a_read=(a/a_mass[:,:,None])@reference_value
        b_read=(bw/b_mass[:,:,None])@alternate_value
        delta=(a_read-b_read).norm(dim=-1)
        a_radius=reference_value.norm(dim=-1)[:,None,:].masked_fill(~reference_valid,0.).amax(-1)
        b_radius=alternate_value.norm(dim=-1)[:,None,:].masked_fill(~alternate_valid,0.).amax(-1)
        bound=2*torch.maximum(a_radius,b_radius)*tv
        assert torch.isfinite(delta).all() and (delta<=bound+2e-10).all()
        coverage.append(torch.stack((tv,delta,bound),dim=-1))
    rows=torch.cat(coverage).reshape(-1,3).cpu() if coverage else torch.empty((0,3),dtype=torch.float64)
    assert len(rows)==len(ids)*QUERY_TILE
    return {"switched_head_tiles":len(ids),"head_tiles":changed.numel(),"rows":len(rows),
            "probability_tv":rows[:,0].tolist(),"read_error_l2":rows[:,1].tolist(),"read_bound_l2":rows[:,2].tolist()}


def trace(model,stack,tokens,previous,original):
    reference=Inputs(model)
    session=Session(model,stack,WIDTH)
    with reference.installed():
        stack.context(None,False)
        hidden=model.model(input_ids=tokens,position_ids=session.positions,use_cache=False).last_hidden_state
    expected=torch.stack([model.lm_head(hidden[:,i:i+1])[:,0].float() for i in range(START-1,WIDTH)],dim=1)
    del hidden
    tested={}
    call=session.backbone.forward

    def capture(module,q,k,v,mask,dropout=0.,scaling=None,**kwargs):
        output,weights=call(module,q,k,v,mask,dropout,scaling,**kwargs)
        position=session.backbone.position
        if position is not None and position%QUERY_TILE==0:
            idx=module.layer_idx
            tile=position//QUERY_TILE
            table=session.backbone.cache[idx].routes[:,:,tile].clone()
            tested.setdefault(idx,[]).append(table)
        return output,weights

    session.backbone.forward=capture
    with session.installed():
        prefix,state=session.prefill("protected",tokens,START)
        decoded=session.decode("protected",tokens,state,START,WIDTH,audit=True)
    vocabulary=diff(expected,torch.cat((prefix[:,None],decoded),dim=1))
    for key in ("matched_tokens","confident_disagreements"):
        assert vocabulary[key]==previous[key]
    session.clear()
    del state
    records={}
    for layer in range(32):
        value=compare(reference.tensors.pop(layer),torch.stack(tested[layer],dim=2))
        assert value["switched_head_tiles"]==sum(int(x[1]) for x in original[str(layer)]["routes"])
        records[str(layer)]=value
    return {"vocabulary":vocabulary,"layers":records}


@torch.inference_mode()
def run(root,source,work,index):
    assert torch.cuda.get_device_name()==GPU
    manifest,fixture=work/"transfer-manifest.json",work/f"transfer-{WIDTH}.json"
    assert read(manifest)["fixture"][str(WIDTH)]["sha256"]==digest(fixture)
    parent=work/f"decode-layer-attribution-{index}.json"
    previous=read(parent)
    _,info,model,stack,_,_=load_checkpoint(root,source,work,RUNS.index((SEEDS[0],"evidence")))
    assert previous["protocol"]=="kam-decode-layer-attribution-v1"
    assert previous["adapter_sha256"]==info["adapter_sha256"]
    data=read(fixture)["retrieval"][:BATCH*GROUPS]
    tokens=torch.tensor([r["ids"] for r in data[index*BATCH:(index+1)*BATCH]],device="cuda")
    protected=previous["results"]["protected"]
    with mixed_precision():
        result=trace(model,stack,tokens,protected["vocabulary"],protected["layers"])
    write_json(work/f"decode-overlap-{index}.json",info | {"protocol":PROTOCOL,"parent_sha256":digest(parent),
        "probe_group":index,"source_sha256":digest(Path(__file__)),"results":result})


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for name in ("root","source","work"):
        p.add_argument(name,type=Path)
    p.add_argument("index",type=int,choices=range(GROUPS))
    a=p.parse_args()
    run(a.root,a.source,a.work,a.index)
