"""Exact in-sample, fresh-layout, gold-address and matched sham controls."""
from argparse import ArgumentParser
import json
from pathlib import Path

import numpy as np
import torch

from fit import (AGES, ARMS, GROUPS, SEEDS, WIDTH, amp, atomic_json, basic, build,
                 predict, tensor_panel)
from panel import digest,make,verify


def address_hook(slot, mix):
    def apply(module, args, result):
        sequence, weights=result
        v=module.projections(args[0])[2]
        at=torch.arange(v.shape[0],device=v.device)
        packed=v.transpose(1,2)[at,slot].reshape(v.shape[0],-1)
        output=module.original.out_proj(packed)
        edited=sequence.clone()
        edited[:,-1]=torch.lerp(sequence[:,-1],output.to(sequence.dtype),mix)
        return edited,weights
    return apply


@torch.inference_mode()
def intervention(net,panel,device,block,mix):
    x,y,t,s=tensor_panel(panel,device)
    out={name:{"rx":[],"both":[],"margin":[]} for name in ("native","target","sham")}
    net.eval()
    for i in range(0,len(x),128):
        xi,yi,ti,si=(v[i:i+128] for v in (x,y,t,s))
        for name,site in (("native",None),("target",ti),("sham",si)):
            handle=None if site is None else net.blocks[block].attn.register_forward_hook(address_hook(site,mix))
            try:
                with amp(device):
                    logits=predict(net,xi)
            finally:
                if handle:
                    handle.remove()
            truth=logits.argmax(-1)==yi
            out[name]["rx"].append(truth.double())
            out[name]["both"].append(truth.reshape(-1,2).all(dim=1).double())
            out[name]["margin"].append(((logits[:,1]-logits[:,0])*(2*yi-1)).double())
    return {name:{k:torch.cat(v).mean().item() for k,v in vals.items()} for name,vals in out.items()}


def run(stage,seed):
    device=torch.device("cuda")
    fit_dir=stage/"rows"/str(seed)
    receipt=json.loads((fit_dir/"fit.safe.json").read_text())
    tape=make(np.random.default_rng(seed+35000),AGES[-1]*GROUPS,WIDTH,"train")
    assert receipt["train_sha256"]==digest(tape)
    subset=np.arange(0,AGES[-1]*GROUPS,256)
    sampled=tuple(v[subset] for v in tape)
    fresh=make(np.random.default_rng(271739),512,WIDTH,"train")
    verify(sampled,"train")
    verify(fresh,"train")
    x,y,_,_=tensor_panel(sampled,device)
    xx,yy,_,_=tensor_panel(fresh,device)
    # The generator uses independently drawn filler and layout. Enforce exact input nonoverlap.
    all_tape={row.tobytes() for row in tape[0].reshape(-1,WIDTH)}
    assert not any(row.tobytes() in all_tape for row in fresh[0].reshape(-1,WIDTH))
    result={"subset_sha256":digest(sampled),"fresh_sha256":digest(fresh),"arms":{}}
    for arm in ARMS:
        net=build(seed,arm).to(device)
        result["arms"][arm]={"trajectory":{}, "address":{}}
        for age in AGES:
            ck=torch.load(fit_dir/f"{arm}-{age}.pt",weights_only=True,map_location="cpu")
            assert (ck["arm"],ck["seed"],ck["step"],ck["train_sha256"])==(
                arm,seed,age,receipt["train_sha256"])
            net.load_state_dict(ck["weights"])
            result["arms"][arm]["trajectory"][age]={"tape":basic(net,x,y,device),
                                                    "fresh":basic(net,xx,yy,device)}
        for b in (0,1):
            for mix in (.25,1.):
                key=f"{b+1}_{mix:g}"
                result["arms"][arm]["address"][key]=intervention(net,fresh,device,b,mix)
    atomic_json(stage/f"oracle-{seed}.safe.json",result)


if __name__=="__main__":
    p=ArgumentParser(description=__doc__)
    p.add_argument("stage",type=Path)
    p.add_argument("seed",type=int,choices=SEEDS)
    a=p.parse_args()
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    with torch.nn.attention.sdpa_kernel(torch.nn.attention.SDPBackend.FLASH_ATTENTION):
        run(a.stage,a.seed)
