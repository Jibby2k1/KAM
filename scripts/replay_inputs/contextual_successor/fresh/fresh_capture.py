"""Capture fixed contextual cosines and frozen current-token probabilities."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from capture_states import MODEL, GPT2LMHeadModel, capture, sha


@torch.inference_mode()
def local(run, model, name, device):
    fit=json.loads((run/"fit-lock.json").read_text())
    locked=json.loads((run/"landmark-receipt.json").read_text())
    if locked["fit_lock"]!=sha(run/"fit-lock.json") or fit["capture"]!=sha(Path(__file__)):
        raise ValueError("fit or inference code differs from registration")
    if fit["state_code"]!=sha(run/"capture_states.py") or fit["protocol"]!=sha(run/"PROTOCOL.md"):
        raise ValueError("state capture differs from registration")
    if any(sha(model/f)!=h for f,h in MODEL.items()):
        raise ValueError("pinned model has changed")
    tape=run/f"{name}.npz"
    if sha(tape)!=locked["domains"][name]["input_sha256"]:
        raise ValueError("candidate tape differs from source receipt")
    with np.load(tape) as f:
        windows=f["windows"].astype(np.int64)
    decoder=GPT2LMHeadModel.from_pretrained(model,local_files_only=True,torch_dtype=torch.float32).to(device).eval()
    lp=[]
    for sub in np.array_split(windows,1+len(windows)//32):
        ids=torch.from_numpy(sub).to(device)
        h=decoder.transformer(ids[:,:128],use_cache=False).last_hidden_state[:,64:]
        logits=decoder.lm_head(h).float()
        label=ids[:,65:]
        val=-F.cross_entropy(logits.flatten(0,1),label.flatten(),reduction="none").reshape(label.shape)
        lp.append(val.cpu().numpy())
    encoded=np.concatenate(lp)
    assert np.isfinite(encoded).all()
    out=run/f"local-{name}.npz"
    np.savez_compressed(out,logp=encoded)
    record={"fit_lock":sha(run/"fit-lock.json"),"tape":sha(tape),"model":MODEL,
            "sha256":sha(out),"nll":float(-encoded.astype(np.float64).mean()),"tokens":encoded.size}
    (run/f"local-{name}.json").write_text(json.dumps(record,indent=2,sort_keys=True)+"\n")


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("run",type=Path)
    cli.add_argument("model",type=Path)
    cli.add_argument("domain",choices=("minutes2023","darwin","mill"))
    cli.add_argument("--device",default="cpu")
    a=cli.parse_args()
    torch.set_num_threads(2)
    local(a.run,a.model,a.domain,torch.device(a.device))
    capture(a.run,a.model,a.domain,torch.device(a.device))
