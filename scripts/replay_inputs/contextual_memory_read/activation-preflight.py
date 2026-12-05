"""Retrospective development-only test of the SiLU operating scale."""
import argparse
import json
from pathlib import Path
import numpy as np
import torch
from context_experiment import SEEDS, base_offset, predict, prepare
from evaluate_read import context
from fit import get, prior
from reader import ContextRead


def run(root,old,base):
    data=get(root,"dev")
    output={}
    for seed in SEEDS:
        train,anchor,_=context(old,base,seed)
        frame=prepare(data,train,anchor)
        receipt=json.loads((root/f"fit-{seed}.json").read_text())
        offset=base_offset(frame,np.asarray(receipt["long_coefficients"]))
        path=root/f"seed-{seed}/silu.pt"
        if prior.stamp(path)!=receipt["arms"]["silu"]["checkpoint"]:
            raise ValueError("SiLU checkpoint changed")
        model=ContextRead("silu")
        checkpoint=torch.load(path,map_location="cpu",weights_only=True)
        model.load_state_dict(checkpoint)
        x=torch.from_numpy(frame["q"].reshape(-1,64)[::13]).float()/4
        with torch.inference_mode():
            u=model.projection(x).abs().numpy()
        variants={}
        for multiplier in (1,2,4,8):
            with torch.no_grad():
                model.projection.weight.copy_(checkpoint["projection.weight"]*multiplier)
            loss=predict(model,frame,offset,receipt["epsilon"])[0].mean()
            variants[str(multiplier)]=float(loss)
        output[str(seed)]={"quantiles":np.quantile(u,[.5,.9,.95,.99,1]).tolist(),"dev_nll":variants}
    return output


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for key in ("root","old","base","output"):
        p.add_argument(key,type=Path)
    a=p.parse_args()
    torch.set_num_threads(1)
    prior.write(a.output,run(a.root,a.old,a.base))
