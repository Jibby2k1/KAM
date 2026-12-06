"""Physically remove and replace selected residual maps on opened held text."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

from adapt import PANELS, BLOCKS, adapter_state, evaluate, initialized, restore
from score_cross import pretrained_cache
from train import SEEDS, read, sha, write


def norm(state,prefix):
    a=state[prefix+".left.weight"].double()
    b=state[prefix+".right.weight"].double()
    return torch.trace((b.T@b)@(a@a.T)).clamp_min(0.).sqrt().item()


def audit(root,seed,device):
    src=root/"held-source.json"
    source=json.loads(src.read_text())
    folder=root/f"seed-{seed}"
    seal_path=folder/"seal.json"
    old_held=json.loads((folder/"held.json").read_text())
    seal=json.loads(seal_path.read_text())
    if old_held["source"]!=sha(src) or old_held["seals"][str(seed)]!=sha(seal_path):
        raise ValueError("different fit or tape")
    maps={}
    for arm in ("retained","independent"):
        select=seal["arms"][arm]["selected"]
        path=folder/f"{arm}-{select}.pt"
        if sha(path)!=seal["arms"][arm]["checkpoints"][str(select)]["sha256"]:
            raise ValueError("different selected adapter")
        maps[arm]=torch.load(path,weights_only=True,map_location="cpu")
    model,_=initialized(root,seed,device)
    initial=adapter_state(model)
    retained,independent=(maps[k] for k in ("retained","independent"))
    keys={i:f"transformer.h.{block}.attn.c_proj" for i,block in enumerate(BLOCKS)}
    configurations={}
    for mask in range(8):
        state=dict(retained)
        for i,prefix in keys.items():
            if not (mask&(1<<i)):
                state[prefix+".right.weight"]=initial[prefix+".right.weight"]
        configurations[f"subset_{mask}"]=state
    ratios={}
    for i,prefix in keys.items():
        state=dict(retained)
        gain=norm(retained,prefix)/norm(independent,prefix)
        state[prefix+".left.weight"]=independent[prefix+".left.weight"]
        state[prefix+".right.weight"]=independent[prefix+".right.weight"]*gain
        ratios[str(BLOCKS[i])]=gain
        configurations[f"replace_{BLOCKS[i]}"]=state
    coefficient=pretrained_cache(device)
    receipt={"main_seal":sha(seal_path),"source":sha(src),"ratios":ratios,"domains":{}}
    for name in PANELS:
        tape,groups=read(root,source,name)
        prior=folder/f"held-{name}.npz"
        if sha(prior)!=old_held["domains"][name]["sha256"]:
            raise ValueError("prior held scores changed")
        with np.load(prior) as f:
            expected={k:f[k] for k in ("groups","initial_retained","retained_retained")}
        out={"groups":np.repeat(groups,64)}
        np.testing.assert_array_equal(out["groups"],expected["groups"])
        for label,state in configurations.items():
            restore(model,state)
            data=evaluate(model,tape,device,coefficient)
            out[label]=data["retained"]
        np.testing.assert_array_equal(out["subset_0"],expected["initial_retained"])
        np.testing.assert_array_equal(out["subset_7"],expected["retained_retained"])
        path=folder/f"layers-{name}.npz"
        if path.exists():
            raise FileExistsError(path)
        np.savez_compressed(path,**out)
        receipt["domains"][name]={"sha256":sha(path),"targets":len(out["groups"])}
    write(folder/"layers.json",receipt)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    p.add_argument("--seed",type=int,choices=SEEDS,required=True)
    p.add_argument("--device",default="cpu")
    a=p.parse_args()
    torch.set_num_threads(2)
    audit(a.root,a.seed,torch.device(a.device))
