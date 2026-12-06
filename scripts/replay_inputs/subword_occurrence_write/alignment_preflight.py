"""Post hoc same-depth fixed-clause alignment and gradient audit."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

from occurrence import Counts, DOMAINS, Write, frame, load, predict, read, sham, weights
from prepare import write


def gradients():
    r=np.random.default_rng(118)
    q=r.normal(size=(12,48)).astype(np.float32)
    k=r.normal(size=(12,5,48)).astype(np.float32)
    p=r.random((12,5))>.2
    p[2]=False
    y=(r.random((12,5))>.7)&p
    f={"q":q,"p":p,"y":y}
    o=r.normal(size=(12,5))
    b=torch.from_numpy(np.exp(r.uniform(-4,0,12)))
    model=Write().double()
    f["q"]=q.astype(np.float64)
    k=k.astype(np.float64)
    idx=slice(None)
    def loss():
        c,ok=read(model,f,o,idx,k)
        return -((1-.15*ok.double())*b+.15*c).log().mean()
    loss().backward()
    at_zero=float(model.shared.weight.grad.abs().max())
    if at_zero!=0:
        raise ValueError("read initialized with a gradient on the dormant projection")
    model.zero_grad()
    with torch.no_grad():
        model.gain.fill_(.17)
    loss().backward()
    errors=[]
    for param,key in ((model.gain,()),(model.shared.weight,(2,3)),(model.shared.weight,(8,17))):
        native=param.detach()[key].item()
        grad=param.grad[key].item()
        step=1e-5
        with torch.no_grad():
            param[key]=native+step
            plus=loss().item()
            param[key]=native-step
            minus=loss().item()
            param[key]=native
        errors.append(abs(grad-(plus-minus)/(2*step)))
    if max(errors)>1e-8:
        raise ValueError("gradient finite difference failed")
    return {"projection_gradient_initial":at_zero,"nonzero_gate_gradient_error":max(errors)}


def audit(root):
    cfg=json.loads((root/"qualification.json").read_text())["dev_fixed_calibration"]
    counts=Counts(load(root,"count-train"))
    results={}
    for name in DOMAINS:
        f=frame(load(root,name),counts)
        rotated,affected=sham(f)
        clean=f["x"]
        edited=clean.copy()
        edited[...,2]=(f["q"][:,None]*rotated).sum(axis=-1)
        a=np.asarray(cfg["clause"])
        original=-np.log(predict(f["b"],(weights(clean@a,f["p"])*f["y"]).sum(-1),f["p"],cfg["gamma"]))
        sham_loss=-np.log(predict(f["b"],(weights(edited@a,f["p"])*f["y"]).sum(-1),f["p"],cfg["gamma"]))
        gain=sham_loss-original
        entries={}
        for label,m in (("all",np.ones(len(gain),bool)),("ambiguous",f["ambiguity"]),("changed",affected)):
            _,idx=np.unique(f["group"][m],return_inverse=True)
            totals=np.bincount(idx)
            sums=np.bincount(idx,weights=gain[m])
            sample=np.random.default_rng(77383).integers(0,len(totals),(5000,len(totals)))
            reps=sums[sample].sum(axis=1)/totals[sample].sum(axis=1)
            entries[label]={"targets":int(m.sum()),"gain":float(gain[m].mean()),"ci95":np.quantile(reps,[.025,.975]).tolist()}
        results[name]=entries
    return {"design":"post hoc fixed-clause rotation; frozen registered read and same within-depth far-slot rotation",
            "gradient_fixture":gradients(),"works":results}


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    a=p.parse_args()
    torch.manual_seed(731)
    torch.set_num_threads(1)
    write(a.root/"alignment-preflight.json",audit(a.root))
