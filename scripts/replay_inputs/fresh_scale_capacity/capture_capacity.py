"""Capture both frozen backbones on identical prefix landmarks."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F
from transformers import GPT2LMHeadModel, GPTNeoForCausalLM

from prepare_dose import read, sha


@torch.inference_mode()
def capture(work,panel,name,model,device):
    lock=json.loads((work/"LOCK.json").read_text())
    assert lock["capture"]==sha(Path(__file__)) and lock["protocol"]==sha(work/"PROTOCOL.md")
    receipt=work/"source-receipt.json"
    src=json.loads(receipt.read_text())
    assert src["lock"]==sha(work/"LOCK.json")
    p=src["domains"][panel]
    assert all(sha(model/k)==v for k,v in lock["models"][name].items())
    kind,layers=(GPT2LMHeadModel,(2,4,6)) if name=="distil" else (GPTNeoForCausalLM,(4,8,12))
    net=kind.from_pretrained(model,local_files_only=True,torch_dtype=torch.float32).to(device).eval()
    net.config.use_cache=False
    tape=read(work/f"{panel}.npz",p["sha256"])
    landmarks=read(work/f"landmarks-{panel}.npz",p["landmarks"])
    reindex=np.concatenate([landmarks["query"],landmarks["keys"]])
    indices=np.unique(reindex)
    windows=landmarks["window"][indices]
    batch=256 if device.type=="cuda" else 32
    h=[]
    for i in range(0,len(windows),batch):
        ids=torch.from_numpy(windows[i:i+batch]).long().to(device)
        ok=ids>=0
        assert ok[:,-1].all()
        positions=torch.arange(ids.shape[1],device=device)[None,:]
        hidden=net.transformer(ids.clamp_min(0),attention_mask=ok,position_ids=positions,
                               use_cache=False,output_hidden_states=True).hidden_states
        h.append(torch.stack([F.normalize(hidden[j][:,-1].float(),dim=-1) for j in layers],dim=1).cpu().numpy())
    states=np.concatenate(h)
    k=np.searchsorted(indices,landmarks["keys"])
    qi=np.searchsorted(indices,landmarks["query"])
    mask=landmarks["candidate"]
    q=np.repeat(qi,mask.sum(-1))
    cos=np.zeros((*mask.shape,len(layers)),dtype=np.float32)
    cos[mask]=np.einsum("nld,nld->nl",states[q],states[k])
    next_tokens=[]
    for group in np.array_split(tape["windows"],1+len(tape["windows"])//32):
        ids=torch.from_numpy(group.astype(np.int64)).to(device)
        h=net.transformer(ids[:,:128],use_cache=False).last_hidden_state[:,64:]
        logits=net.lm_head(h).float()
        y=ids[:,65:]
        next_tokens.append((-F.cross_entropy(logits.flatten(0,1),y.flatten(),reduction="none")).view_as(y).cpu().numpy())
    logp=np.concatenate(next_tokens)
    assert logp.shape==tape["windows"][:,65:].shape and np.isfinite(logp).all() and np.isfinite(cos).all()
    out=work/f"{name}-{panel}.npz"
    np.savez_compressed(out,logp=logp,cosine=cos,mask=mask,row=landmarks["row"],step=landmarks["step"])
    record=dict(source_receipt=sha(receipt),lock=sha(work/"LOCK.json"),arrays=sha(out),device=str(device),
                layers=list(layers),torch=str(torch.__version__))
    (work/f"{name}-{panel}.json").write_text(json.dumps(record,indent=2,sort_keys=True)+"\n")


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("work",type=Path)
    cli.add_argument("panel",choices=("rba","adams","twain","jacobs"))
    cli.add_argument("mode",choices=("distil","neo"))
    cli.add_argument("model",type=Path)
    cli.add_argument("--device",default="cuda")
    a=cli.parse_args()
    torch.set_num_threads(2)
    capture(a.work,a.panel,a.mode,a.model,torch.device(a.device))
