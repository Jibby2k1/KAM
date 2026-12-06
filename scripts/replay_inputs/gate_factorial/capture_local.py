"""Capture the frozen correct-token local probabilities before any cache arithmetic."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from score_cross import pinned_model
from train import Decoder, SEEDS, read, sha, write

PROTOCOL="483f68241a7e1ba4ce744745269dfa3bc7ef0220528160cb675c8ec66f253c6b"
DOMAINS=("dev","fomc","verne","dumas")


@torch.inference_mode()
def capture(root,fit,arm,device):
    lock=json.loads((root/"lock.json").read_text())
    receipt_path=root/"source-receipt.json"
    receipt=json.loads(receipt_path.read_text())
    if lock["protocol"]!=PROTOCOL or sha(root/"PROTOCOL.md")!=PROTOCOL or sha(receipt_path)!=lock["source"]:
        raise ValueError("changed protocol or source")
    fixed=arm=="pretrained"
    if fixed:
        model=pinned_model(root,device)
    else:
        d=fit/f"seed-{arm}"
        seal=d/"seal.json"
        if sha(seal)!=lock["seals"][arm] or sha(d/"retained.pt")!=json.loads(seal.read_text())["arms"]["retained"]["sha256"]:
            raise ValueError("inherited fit differs from lock")
        model=Decoder().to(device).eval()
        model.load_state_dict(torch.load(d/"retained.pt",map_location=device,weights_only=True))
    out={"lock":sha(root/"lock.json"),"code":sha(Path(__file__)),"arm":arm,"domains":{}}
    for name in DOMAINS:
        tape,groups=read(root,receipt,name)
        result=[]
        for i in range(0,len(groups),8):
            window=torch.from_numpy(tape["windows"][i:i+8]).to(device)
            x=window[:,:128].long()
            y=window[:,65:].long()
            if fixed:
                h=model.transformer(x,use_cache=False).last_hidden_state[:,64:]
                logits=model.lm_head(h)
            else:
                with torch.autocast(device_type=device.type,dtype=torch.bfloat16,enabled=device.type=="cuda"):
                    logits=model(x)
            lp=-F.cross_entropy(logits.float().flatten(0,1),y.flatten(),reduction="none").reshape(y.shape)
            result.append(lp.cpu().numpy())
        dest=root/f"{arm}-{name}.npz"
        if dest.exists():
            raise FileExistsError(dest)
        arr=np.concatenate(result)
        if arr.shape!=(len(groups),64) or not np.isfinite(arr).all():
            raise ValueError("incorrect model output")
        np.savez_compressed(dest,logp=arr)
        out["domains"][name]={"sha256":sha(dest),"targets":int(arr.size),
                              "raw_local_nll":float(-arr.mean(dtype=np.float64))}
    write(root/f"{arm}-capture.json",out)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("arm",choices=("pretrained",*(str(s) for s in SEEDS)))
    p.add_argument("root",type=Path)
    p.add_argument("fit",type=Path)
    p.add_argument("--device",default="cpu")
    a=p.parse_args()
    torch.set_num_threads(2)
    capture(a.root,a.fit,a.arm,torch.device(a.device))
