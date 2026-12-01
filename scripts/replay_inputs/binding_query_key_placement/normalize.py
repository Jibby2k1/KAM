"""Trace where the four-view cosine interaction enters the fixed affine score."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

from run import ARMS, Reader, check_metrics, coefficients, digest, fit, fixed_axes, panel, state_digest


@torch.no_grad()
def evaluate(model, views, axes):
    q,k,y=views
    q = q + model.outs[0](model.ins[0](q))
    k = k + model.outs[1](model.ins[1](k))
    dots = (q.unsqueeze(-2) * k).sum(-1)
    q_norm = q.norm(dim=-1, keepdim=True)
    k_norm = k.norm(dim=-1)
    key_inverse = 1 / k_norm
    contrast_sum = (dots[...,1]-dots[...,0]) * key_inverse.mean(-1)
    contrast_norm = dots.mean(-1) * (key_inverse[...,1]-key_inverse[...,0])
    native = dots / q_norm / k_norm
    assert (native[...,1]-native[...,0]-(contrast_sum+contrast_norm)/q_norm.squeeze(-1)).abs().max()<1e-10
    exact_logits = model(views[0],views[1]) / 5
    assert (native-exact_logits).abs().max() < 1e-10
    key_input=views[1]
    key_axes=torch.from_numpy(axes[1])
    u_minus_av=(key_input@key_axes[:,1])-(key_input@key_axes[:,0])
    ideal=torch.rsqrt(1+u_minus_av.square())
    assert (ideal.max(-1).values-1).abs().max()<1e-12
    assert (ideal.min(-1).values-1/np.sqrt(5)).abs().max()<1e-12
    arms={
      "native":native,
      "key_only_normalization":dots/k_norm,
      "query_only_normalization":dots/q_norm,
      "raw":dots,
      "shared_key_norm":dots / q_norm / k_norm.mean(-1,keepdim=True),
      "exchange_key_norm":dots / q_norm / k_norm.flip(-1),
      "norm_only":key_inverse,
      "analytic_ideal":ideal,
      "analytic_ideal_exchanged":ideal.flip(-1),
    }
    strict={}
    for name,score in arms.items():
        strict[name]=int((y*(score[...,1]-score[...,0])>1e-9).all(-1).sum())
    assert strict["key_only_normalization"]==strict["native"]
    assert strict["analytic_ideal"]==len(y) and strict["analytic_ideal_exchanged"]==0
    assert (y*(dots[...,1]-dots[...,0])).mean(-1).abs().max()<1e-10
    return dict(conditions=strict,groups=len(y),
                norm_term_signed_average=float((y*contrast_norm/q_norm.squeeze(-1)).mean()),
                numerator_term_signed_average=float((y*contrast_sum/q_norm.squeeze(-1)).mean()))


def main(output, selection):
    root=Path(__file__).resolve().parent
    lock=json.loads((root/"normalization-lock.json").read_text())
    for path,pin in lock.items():
        actual=selection if path=="selection.json" else root/path
        assert digest(actual)==pin
    plan=json.loads((root/"protocol.json").read_bytes())
    selected=json.loads(selection.read_bytes())
    width=plan["feature_width"]
    torch.set_default_dtype(torch.float64)
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    frozen=[]
    for seed in plan["seeds"]:
        axes=fixed_axes(seed,width)
        fitting=panel(axes,coefficients(seed,1,plan["fit_groups"],plan["fit_noise"],width),"key")
        dev=panel(axes,coefficients(seed,2,plan["dev_groups"],plan["dev_noise"],width),"key")
        init=state_digest(Reader(width,plan["head_width"],ARMS["affine"],False,seed+211).state_dict())
        model,receipt,_=fit(plan, seed,"key","affine",True,fitting,dev,init)
        expected=next(row for row in selected if row["seed"]==seed and row["lane"]=="key"
                      and row["head"]=="affine" and row["cosine"])
        assert receipt==expected
        assert check_metrics(model,dev)["nll"]==next(v["development"]["nll"] for v in expected["trajectory"]
                                                      if v["epoch"]==expected["selected_epoch"])
        frozen.append((seed,axes,model))
    results=[]
    for seed,axes,model in frozen:
        for block,noise in ((4,.45),(5,.90)):
            fresh=coefficients(seed,block,plan["sealed_groups"],noise,width)
            data=panel(axes,fresh,"key")
            results.append(dict(seed=seed,noise=noise,**evaluate(model,data,axes)))
    passed=all(row["conditions"]["native"]/row["groups"]>=.99
               and row["conditions"]["key_only_normalization"]/row["groups"]>=.99
               and row["conditions"]["query_only_normalization"]==row["conditions"]["shared_key_norm"]==0
               for row in results)
    with output.open("x") as handle:
        handle.write(json.dumps(dict(results=results,passed=passed,selection_sha256=digest(selection),
                                     lock_sha256=digest(root/"normalization-lock.json")),
                                indent=2, sort_keys=True)+"\n")
    print(passed,{arm:sum(row["conditions"][arm] for row in results) for arm in results[0]["conditions"]})


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output",type=Path)
    parser.add_argument("selection",type=Path)
    args=parser.parse_args()
    main(args.output,args.selection)
