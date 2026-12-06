"""Read aligned full-context speech targets in float32 without exposing labels."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F
from transformers import GPT2LMHeadModel,GPTNeoForCausalLM

from prepare_dose import read,sha

FORMATS=("raw","flat","speaker_seams","prose_seams")


@torch.inference_mode()
def run(work,model,mode,dates,device):
    f=work/"LOCK.json"
    lock=json.loads(f.read_text())
    assert lock["capture"]==sha(Path(__file__)) and lock["protocol"]==sha(work/"PROTOCOL.md")
    rec=work/"source-receipt.json"
    inventory=json.loads(rec.read_text())
    assert inventory["lock"]==sha(f)
    assert all(sha(model/k)==v for k,v in lock["models"][mode].items())
    kind=GPT2LMHeadModel if mode=="distil" else GPTNeoForCausalLM
    net=kind.from_pretrained(model,local_files_only=True,torch_dtype=torch.float32).to(device).eval()
    for date in dates:
        src=inventory["domains"][date]
        data=read(work/f"pairs-{date}.npz",src["sha256"])
        out={}
        for form in FORMATS:
            unique,inverse=np.unique(data[f"{form}_x"],axis=0,return_inverse=True)
            target=data["target"].astype(np.int64)
            log=[]
            # Repeated contexts share the same logits, but can carry different labels.
            for i in range(0,len(unique),128):
                ids=torch.from_numpy(unique[i:i+128].astype(np.int64)).to(device)
                h=net.transformer(ids,use_cache=False).last_hidden_state[:,-2:]
                probs=net.lm_head(h).float().log_softmax(-1)
                selected=np.flatnonzero((inverse>=i)&(inverse<i+len(ids)))
                position=torch.from_numpy(inverse[selected]-i).long().to(device)
                label=torch.from_numpy(np.stack([unique[inverse[selected],-1].astype(np.int64),
                                                  target[selected]],axis=-1)).to(device)
                lp=torch.gather(probs[position],-1,label[...,None]).squeeze(-1).cpu().numpy()
                log.append((selected,lp))
            scores=np.empty((len(target),2),dtype=np.float32)
            for idx,x in log:
                scores[idx]=x
            assert np.isfinite(scores).all()
            out[form]=scores
        dest=work/f"{mode}-{date}.npz"
        np.savez_compressed(dest,**out)
        seal=dict(lock=sha(f),source=sha(rec),tape=src["sha256"],sha256=sha(dest),torch=str(torch.__version__),
                  device=str(device),targets=len(data["target"]))
        (work/f"{mode}-{date}.json").write_text(json.dumps(seal,indent=2,sort_keys=True)+"\n")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("work",type=Path)
    p.add_argument("model",type=Path)
    p.add_argument("mode",choices=("distil","neo"))
    p.add_argument("dates",nargs="+")
    p.add_argument("--device",default="cuda")
    a=p.parse_args()
    torch.set_num_threads(2)
    run(a.work,a.model,a.mode,a.dates,torch.device(a.device))
