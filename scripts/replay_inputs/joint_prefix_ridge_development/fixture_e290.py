"""Independent per-prefix solves, ridge gradients and shared-forward checks."""

from argparse import ArgumentParser
from pathlib import Path
import json

import torch

from adaptive_readout import FEATURES, RIDGE, angles_and_targets, batch_solve, construct


def direct(x,y,theta):
    output=[]
    eye=torch.eye(x.shape[-1],dtype=x.dtype)
    for h,target in zip(x,y,strict=True):
        forecast=[]
        for i,q in enumerate(h):
            before=h[:i]
            gram=RIDGE*eye+before.T@before
            rhs=RIDGE*theta+before.T@target[:i]
            forecast.append(q@torch.linalg.solve(gram,rhs))
        output.append(torch.stack(forecast))
    return torch.stack(output)


def fixture():
    torch.set_num_threads(1)
    gen=torch.Generator().manual_seed(290103)
    h=torch.randn(4,9,FEATURES,generator=gen,dtype=torch.float64)
    y=torch.randn(4,9,generator=gen,dtype=torch.float64)
    p=torch.randn(FEATURES,generator=gen,dtype=torch.float64)
    model_y,info=batch_solve(h,y,p)
    exact=direct(h,y,p)
    torch.testing.assert_close(model_y,exact,rtol=1e-12,atol=1e-12)
    assert not bool(info.any())
    for i in range(h.size(1)):
        change=y.clone()
        change[:,i:]+=4.0
        observed,_=batch_solve(h,change,p)
        assert torch.equal(model_y[:,:i+1],observed[:,:i+1])
    edited=y.clone()
    edited[0]+=1
    assert torch.equal(batch_solve(h,edited,p)[0][1:],model_y[1:])
    h.requires_grad_(True)
    prediction,_=batch_solve(h,y,p)
    derivative,=torch.autograd.grad(prediction.square().sum(),h)
    delta=torch.zeros_like(h); delta[0,2,3]=1e-5
    finite=(batch_solve(h+delta,y,p)[0].square().sum()-batch_solve(h-delta,y,p)[0].square().sum())/(2e-5)
    torch.testing.assert_close(finite,derivative[0,2,3],rtol=1e-7,atol=1e-7)
    counts={}
    for seed in [290031,290047,290059,290063,290087]:
        tok,gold,_,_=angles_and_targets(seed,"generated_fixture",4)
        assert not torch.equal(tok,angles_and_targets(seed,"fit",4)[0])
        both=[construct(seed,bank,adaptive=True) for bank in (False,True)]
        methods=[]
        for net in both:
            with torch.no_grad():
                pred,_=net(tok,gold)
                methods.append(pred)
        size=[sum(t.numel() for t in m.parameters()) for m in both]
        assert abs(size[0]-size[1])/size[1]<.005
        torch.testing.assert_close(*methods,rtol=2e-5,atol=1e-6)
        counts[str(seed)]=size
    return {"generated_only":True,"prefixes_against_independent_fp64":36,"causal_exact_queries":9,
            "separate_episode_state":True,"feature_gradient_against_central_difference":True,
            "shared_initial_predictions_match":True,"parameter_counts_T1_K1":counts}


if __name__=="__main__":
    parser=ArgumentParser(description=__doc__)
    parser.add_argument("--output",type=Path,required=True)
    args=parser.parse_args()
    with args.output.open('x') as f:
        json.dump(fixture(),f,sort_keys=True,separators=(',',':'))
        f.write('\n')
