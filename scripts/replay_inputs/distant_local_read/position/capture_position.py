"""Cross absolute offsets with fixed-length prefix-content controls."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from transformers import GPT2LMHeadModel, GPTNeoForCausalLM


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def read(p):
    return json.loads(Path(p).read_text())


def collect(net,x,y,offset,mask,device):
    ready=[]
    pos=torch.arange(offset,offset+x.shape[1],device=device)[None,:]
    with torch.inference_mode():
        for i in range(0,len(y),32):
            ids=torch.as_tensor(x[i:i+32].astype(np.int64),device=device)
            label=torch.as_tensor(y[i:i+32,None].astype(np.int64),device=device)
            m=None if mask is None else torch.as_tensor(mask,device=device)[None,:].expand(len(ids),-1)
            h=net.transformer(ids,position_ids=pos,attention_mask=m,use_cache=False).last_hidden_state[:,-1]
            scores=net.lm_head(h).float().log_softmax(dim=1)
            ready.append(scores.gather(1,label).squeeze(1).cpu().numpy())
    p=np.concatenate(ready)
    assert np.isfinite(p).all()
    return p


def run(work,checkpoint,mode,names,device):
    seal=read(work/"CAPTURE_LOCK.json")
    assert seal["capture"]==sha(Path(__file__)) and sha(work/"sources.json")==seal["source"]
    assert all(sha(checkpoint/k)==v for k,v in seal["models"][mode].items())
    specs=read(work/"sources.json")["domains"]
    cls={"distil":GPT2LMHeadModel,"neo":GPTNeoForCausalLM}[mode]
    net=cls.from_pretrained(checkpoint,local_files_only=True,torch_dtype=torch.float32).to(device).eval()
    for k in names:
        tape=work/f"position-{k}.npz"
        assert sha(tape)==specs[k]["tape"]
        with np.load(tape,allow_pickle=False) as f:
            d={key:f[key] for key in f.files}
        x,y=d["x"],d["y"]
        donor=np.concatenate((d["donor"],x[:,384:]),axis=1)
        block=np.concatenate((x[:,128:256],x[:,:128],x[:,256:]),axis=1)
        for variant in (donor,block):
            np.testing.assert_array_equal(variant[:,-128:],x[:,-128:])
        prefix_mask=np.r_[np.zeros(384,np.int64),np.ones(128,np.int64)]
        out={f"offset{p}":collect(net,x[:,-128:],y,p,None,device) for p in (0,64,128,256,384)}
        for key,inp,mask in (("full",x,None),("donor",donor,None),("blocks",block,None),("masked",x,prefix_mask)):
            out[key]=collect(net,inp,y,0,mask,device)
        dest=work/f"{mode}-{k}.npz"
        np.savez_compressed(dest,**out)
        (work/f"{mode}-{k}.json").write_text(json.dumps(
            dict(lock=sha(work/"CAPTURE_LOCK.json"),sha256=sha(dest),tape=sha(tape),
                 gpu=torch.cuda.get_device_name(device)),sort_keys=True,indent=2)+"\n")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("work",type=Path)
    p.add_argument("model",type=Path)
    p.add_argument("mode",choices=("distil","neo"))
    p.add_argument("names",nargs="+")
    args=p.parse_args()
    torch.set_num_threads(2)
    run(args.work,args.model,args.mode,args.names,torch.device("cuda"))
