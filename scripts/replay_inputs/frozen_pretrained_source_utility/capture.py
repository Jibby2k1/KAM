"""Read frozen predictor features without fitting on the evaluation splits."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch
from transformers import AutoModelForCausalLM

from prepare import TARGETS, WINDOW, sha_file

BATCH=8
LOCAL=256
SLOTS=24


def read(path):
    return json.loads(path.read_text())


def write(path,obj):
    path.write_text(json.dumps(obj,indent=2,sort_keys=True)+"\n")


def logits(net,ids,start):
    p=torch.arange(start,start+ids.shape[1],device=ids.device)[None]
    return net.model(input_ids=ids,position_ids=p,use_cache=False).last_hidden_state


def observed(net,hidden,y):
    # No time-by-vocabulary tensor is retained beyond this bounded chunk.
    h=hidden.reshape(-1,hidden.shape[-1])
    flat=y.reshape(-1)
    out=[]
    for i in range(0,len(h),384):
        j=slice(i,i+384)
        q=net.lm_head(h[j]).float().log_softmax(-1)
        out.append(q.gather(-1,flat[j,None]).squeeze(-1))
    return torch.cat(out).reshape_as(y)


def forward(net,raw,bank):
    start=WINDOW-LOCAL-1
    small=logits(net,raw[:,start:-1],start)[:,-TARGETS:]
    big=logits(net,raw[:,:-1],0)
    prefix=observed(net,big,raw[:,1:])
    y=raw[:,-TARGETS:]
    logp=net.lm_head(small).float().log_softmax(-1)
    local=logp.gather(-1,y.unsqueeze(-1)).squeeze(-1)
    loc,depth=bank.unbind(-1)
    valid=depth>0
    time=torch.arange(WINDOW-TARGETS,WINDOW,device=raw.device)
    age=time[None,:,None]-loc
    assert torch.all(~valid|((loc<time[None,:,None])&(loc>0)))
    j=torch.arange(len(raw),device=raw.device)[:,None,None]
    value=raw[j,loc]
    src=prefix[j,(loc-1).clamp_min(0)].masked_fill(~valid,0)
    q=logp.gather(-1,value).masked_fill(~valid,0)
    label=(value==y.unsqueeze(-1))&valid
    same=(value.unsqueeze(-1)==value.unsqueeze(-2))&valid.unsqueeze(-2)
    multiplicity=same.sum(-1)/valid.sum(-1,keepdim=True).clamp_min(1)
    active=q.masked_fill(~valid,0)
    return dict(local=local,full=prefix[:,-TARGETS:],query=active,source=src,
                valid=valid,gold=label,depth=depth,age=age,value=value,dup=multiplicity)


@torch.inference_mode()
def run(root,role,smoke):
    if role in ("book","fr"):
        tape=root/"transfer_tape"
        shelf=root/"transfer_bank"
    else:
        tape=root/"tape"
        shelf=root/"bank"
    tape_receipt=read(tape/"receipt.json")
    bank_receipt=read(shelf/"receipt.json")
    identity=sha_file(tape/"receipt.json")
    assert bank_receipt["tape"]==identity
    f=tape/f"{role}.npz"
    g=shelf/f"{role}.npy"
    assert sha_file(f)==tape_receipt["roles"][role]["sha256"]
    assert sha_file(g)==bank_receipt["roles"][role]["hash"]
    lock=read(root/"CHECKPOINT_LOCK.json")
    weights=root/"checkpoint"/"model.safetensors"
    assert sha_file(weights)==lock["files"][weights.name]["sha256"]
    net=AutoModelForCausalLM.from_pretrained(root/"checkpoint",local_files_only=True,
                                          dtype=torch.bfloat16,attn_implementation="sdpa").eval().cuda()
    ds=np.load(f,allow_pickle=False)
    raw=ds["tokens"]
    domains=ds["hosts"]
    bank=np.load(g,allow_pickle=False)
    subset=slice(0,16) if smoke else slice(None)
    raw,domains,bank=raw[subset],domains[subset],bank[subset]
    values={}
    for i in range(0,len(raw),BATCH):
        x=torch.from_numpy(raw[i:i+BATCH].astype(np.int64)).cuda()
        a=torch.from_numpy(bank[i:i+BATCH].astype(np.int64)).cuda()
        output=forward(net,x,a)
        if smoke:
            changed=x.clone()
            changed[:,-16:]=(changed[:,-16:]+7)%net.config.vocab_size
            probe=forward(net,changed,a)
            for k in ("local","full","query","source"):
                torch.testing.assert_close(probe[k][:,:-16],output[k][:,:-16],rtol=0,atol=1e-6)
        for k,v in output.items():
            da=v.cpu().numpy()
            assert np.isfinite(da).all()
            values.setdefault(k,[]).append(da.reshape(-1,*da.shape[2:]))
    out=root/("smoke" if smoke else "features")
    out.mkdir(exist_ok=True,mode=0o700)
    p=out/f"{role}.npz"
    np.savez_compressed(p,docs=np.repeat(domains,TARGETS),**{k:np.concatenate(v) for k,v in values.items()})
    write(out/f"{role}.json",dict(role=role,windows=len(domains),groups=len(set(domains.tolist())),
          targets=len(domains)*TARGETS,tape=identity,bank=sha_file(shelf/"receipt.json"),sha256=sha_file(p),
          weights=lock["files"][weights.name]["sha256"],code=sha_file(Path(__file__)),
          torch=torch.__version__,gpu=torch.cuda.get_device_name()))


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("root",type=Path)
    p.add_argument("role",choices=("train","validation","test","book","fr"))
    p.add_argument("--smoke",action="store_true")
    a=p.parse_args()
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    run(a.root,a.role,a.smoke)
