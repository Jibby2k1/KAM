"""Capture fixed-position contextual similarities from the registered input masks."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from capture_states import GPT2LMHeadModel, MODEL, LAYERS
from prepare_dose import ARMS, PANELS, read, sha


@torch.inference_mode()
def run(work, model, name, device):
    lock=json.loads((work/"LOCK.json").read_text())
    inp=json.loads((work/"input-receipt.json").read_text())
    assert lock["protocol"]==sha(work/"PROTOCOL.md") and lock["capture"]==sha(Path(__file__))
    assert inp["lock"]==sha(work/"LOCK.json")
    if any(sha(model/f)!=h for f,h in MODEL.items()):
        raise ValueError("pinned decoder differs")
    a=read(work/f"input-{name}.npz",inp["domains"][name]["sha256"])
    assert tuple(a["names"])==ARMS
    net=GPT2LMHeadModel.from_pretrained(model,local_files_only=True,torch_dtype=torch.float32).to(device).eval()
    vals=[]
    batch=256 if device.type=="cuda" else 32
    for i in range(0,len(a["tokens"]),batch):
        ids=torch.from_numpy(a["tokens"][i:i+batch]).long().to(device)
        valid=ids>=0
        assert valid[:,-1].all()
        # Explicit positions guarantee the final token keeps its original position after masking.
        positions=torch.arange(ids.shape[1],device=device)[None,:]
        states=net.transformer(ids.clamp_min(0),attention_mask=valid,position_ids=positions,
                               output_hidden_states=True,use_cache=False).hidden_states
        vals.append(torch.stack([F.normalize(states[layer][:,-1].float(),dim=-1) for layer in LAYERS],dim=1)
                    .cpu().numpy())
    hidden=np.concatenate(vals)
    assert np.isfinite(hidden).all()
    n=a["mask"].sum(-1)
    out={}
    for i,tag in enumerate(ARMS):
        q=np.repeat(a["q"][i],n)
        k=a["k"][i]
        sim=np.einsum("nld,nld->nl",hidden[q],hidden[k])
        slots=np.zeros((*a["mask"].shape,len(LAYERS)),dtype=np.float32)
        slots[a["mask"]]=sim
        out[tag]=slots
        np.testing.assert_array_equal(slots[...,0],out["full"][...,0])
    path=work/f"capture-{name}.npz"
    np.savez_compressed(path,**out,row=a["row"],step=a["step"],mask=a["mask"],layers=np.asarray(LAYERS))
    rec={"capture":sha(Path(__file__)),"lock":sha(work/"LOCK.json"),"input":inp["domains"][name]["sha256"],
         "sha256":sha(path),"device":str(device),"torch":str(torch.__version__)}
    (work/f"capture-{name}.json").write_text(json.dumps(rec,indent=2,sort_keys=True)+"\n")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("work",type=Path)
    p.add_argument("model",type=Path)
    p.add_argument("panel",choices=PANELS)
    p.add_argument("--device",default="cpu")
    a=p.parse_args()
    torch.set_num_threads(2)
    run(a.work,a.model,a.panel,torch.device(a.device))
