"""Verify tangent matching, the loss identity and actual swapped output maps."""
import argparse
from pathlib import Path

import numpy as np
import torch

from fiber_model import load, p_gold, train_loss
from fit_fiber import ARRAYS, representative
from score_fiber import intervention


def run(parent,model):
    reg=__import__("json").loads((parent/"sources.json").read_text())["domains"]
    key="rba-2025-02-18"
    data=load(parent,model,key,reg[key]["sha256"],"press")
    base=data["common"]+data["coeff"]*(data["w"]*data["hit"]).sum(1)
    for mode in ("record","group"):
        np.testing.assert_allclose(p_gold(data,mode,np.zeros(6)),base,atol=2e-15,rtol=0)
    torch_data={k:torch.from_numpy(data[k]) for k in ARRAYS}
    theta=torch.zeros(6,dtype=torch.float64,requires_grad=True)
    grads=[]
    for mode in ("record","group"):
        loss=train_loss(theta,torch_data,None,mode,"ordinary")
        grads.append(torch.autograd.grad(loss,theta)[0].numpy())
    np.testing.assert_allclose(*grads,atol=1e-15,rtol=0)
    picked=representative(data,187).numpy()
    eligible=data["hit"].any(1)
    expected=(np.log(data["w"].sum(1,where=data["hit"])[eligible])-np.log(data["w"][np.arange(len(base)),picked][eligible]))
    offsets=[]
    for theta in (.1*np.arange(-3,3),.6*np.arange(-3,3)):
        from fiber_model import record_probs_np
        w=record_probs_np(data["group"],data["w"],theta)
        group_mass=(w*data["hit"]).sum(1)[eligible]
        record_mass=w[np.arange(len(base)),picked][eligible]
        offsets.append(np.log(group_mass)-np.log(record_mass))
    for y in offsets:
        np.testing.assert_allclose(y,expected,rtol=0,atol=2e-15)
    ready,matched,p,s=intervention(data)
    np.testing.assert_array_equal(s,data["hit"])
    assert (ready&matched).sum()>0 and not (data["hit"][ready]&p[ready]).any()
    print(model,len(base),"targets; shared initial gradient and literal loss offset;",
          int(ready.sum()),"eligible swaps,",int(matched.sum()),"multiplicity matched")


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("parent",type=Path)
    a=p.parse_args()
    for model in ("distil","neo"):
        run(a.parent,model)
