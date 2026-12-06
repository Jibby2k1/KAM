"""Capture GPT-Neo local probabilities and full fixed-depth cosine scores."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F
from transformers import GPTNeoForCausalLM

from prepare_dose import read, sha

LAYERS=(4,8,12)
PANELS=("dev","ecb","dubois","keller")


@torch.inference_mode()
def run(work, model, panel, device):
    lock=json.loads((work/"LOCK.json").read_text())
    proof=json.loads((work/"tokenizer-parity.json").read_text())
    assert lock["capture"]==sha(Path(__file__)) and lock["protocol"]==sha(work/"PROTOCOL.md")
    assert lock["tokenizer_parity"]==sha(work/"tokenizer-parity.json")
    assert all(sha(model/name)==proof["sha256"][name] for name in ("config.json","model.safetensors"))
    net=GPTNeoForCausalLM.from_pretrained(model,local_files_only=True,torch_dtype=torch.float32).to(device).eval()
    net.config.use_cache=False
    assert net.config.num_layers==12 and net.config.vocab_size==50257
    raw=json.loads((work/"inputs.json").read_text())
    assert lock["inputs"]==sha(work/"inputs.json")
    spec=raw[panel]
    a=read(work/f"landmarks-{panel}.npz",spec["landmarks"])
    tape=read(work/f"tape-{panel}.npz",spec["tape"])
    ix=a["q"][0]
    ages=a["k"][0]
    indices=np.unique(np.concatenate([ix,ages]))
    windows=a["tokens"][indices]
    all_cos=[]
    batch=256 if device.type=="cuda" else 32
    for i in range(0,len(windows),batch):
        ids=torch.from_numpy(windows[i:i+batch]).long().to(device)
        mask=ids>=0
        assert mask[:,-1].all()
        positions=torch.arange(ids.shape[1],device=device)[None,:]
        layers=net.transformer(ids.clamp_min(0),attention_mask=mask,position_ids=positions,
                               use_cache=False,output_hidden_states=True).hidden_states
        all_cos.append(torch.stack([F.normalize(layers[j][:,-1].float(),dim=-1) for j in LAYERS],dim=1)
                       .cpu().numpy())
    h=np.concatenate(all_cos)
    assert np.isfinite(h).all()
    q=np.repeat(np.searchsorted(indices,ix),a["mask"].sum(-1))
    k=np.searchsorted(indices,ages)
    feature=np.zeros((*a["mask"].shape,len(LAYERS)),dtype=np.float32)
    feature[a["mask"]]=np.einsum("nld,nld->nl",h[q],h[k])
    logps=[]
    for part in np.array_split(tape["windows"],1+len(tape["windows"])//32):
        ids=torch.from_numpy(part.astype(np.int64)).to(device)
        state=net.transformer(ids[:,:128],use_cache=False).last_hidden_state[:,64:]
        logits=net.lm_head(state).float()
        y=ids[:,65:]
        logps.append((-F.cross_entropy(logits.flatten(0,1),y.flatten(),reduction="none")).view_as(y).cpu().numpy())
    logp=np.concatenate(logps)
    assert logp.shape==tape["windows"][:,65:].shape and np.isfinite(logp).all()
    out=work/f"neo-{panel}.npz"
    np.savez_compressed(out,logp=logp,cosine=feature,mask=a["mask"],row=a["row"],step=a["step"])
    receipt={"lock":sha(work/"LOCK.json"),"data":spec,"sha256":sha(out),"device":str(device),
             "torch":str(torch.__version__),"layers":list(LAYERS),"max_cosine":float(feature.max())}
    (work/f"neo-{panel}.json").write_text(json.dumps(receipt,indent=2,sort_keys=True)+"\n")


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("work",type=Path)
    cli.add_argument("model",type=Path)
    cli.add_argument("panel",choices=PANELS)
    cli.add_argument("--device",default="cuda")
    a=cli.parse_args()
    torch.set_num_threads(2)
    run(a.work,a.model,a.panel,torch.device(a.device))
