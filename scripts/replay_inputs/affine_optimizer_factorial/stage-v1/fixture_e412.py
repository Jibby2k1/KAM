"""Check invariant storage and isolate the anchored decay term on generated gradients."""
from fractions import Fraction
import json

import torch

from head_factorial_e412 import FactorialHead
from head_moments_e408 import HeadMoments


def params(dtype, weight, bias):
    return torch.nn.Parameter(weight.to(dtype).clone()), torch.nn.Parameter(bias.to(dtype).clone())


def step(test, gw, gc, mu):
    test.weight.grad = gw.to(test.weight.dtype)
    test.bias.grad = gc.to(test.bias.dtype)
    test.step(mu)


def bits(value):
    if value.dtype == torch.bfloat16:
        return value.detach().view(torch.int16)
    if value.dtype == torch.float32:
        return value.detach().view(torch.int32)
    return value.detach().view(torch.int64)


def main():
    rng=torch.Generator().manual_seed(412293)
    cases=0
    for dtype in (torch.bfloat16,torch.float32,torch.float64):
        shape=(4,7)
        cfg={"lr":.003,"betas":(.9,.98),"eps":1e-8,"weight_decay":.01}
        weight=torch.randn(shape,generator=rng,dtype=torch.float64)
        bias=torch.zeros(4,dtype=torch.float64)
        w, c=params(dtype,weight,bias)
        rw,rc=params(dtype,weight,bias)
        reference=HeadMoments(torch,rw,rc,rw.detach().clone(),**cfg)
        treated=FactorialHead(torch,w,c,w.detach().clone(),role="invariant-physical",**cfg)
        for index in range(48):
            gw=torch.randn(shape,generator=rng,dtype=torch.float64)
            gc=torch.randn(4,generator=rng,dtype=torch.float64)
            mu=torch.randn(7,generator=rng,dtype=torch.float64)*(index%5)
            step(reference,gw,gc,torch.zeros_like(mu))
            step(treated,gw,gc,mu)
            assert torch.equal(bits(reference.weight),bits(treated.weight))
            assert torch.equal(bits(reference.bias),bits(treated.bias))
            assert all(torch.equal(getattr(reference,name),getattr(treated,name))
                       for name in ("mW","mc","vW","vc","CWc"))
            cases+=1
    ones=torch.ones((1,1),dtype=torch.float64)
    bias=torch.zeros(1,dtype=torch.float64)
    mu=torch.tensor([2.0],dtype=torch.float64)
    gw=torch.tensor([[0.75]],dtype=torch.float64)
    gc=torch.tensor([0.5],dtype=torch.float64)
    outs={}
    for mode in ("invariant","centered"):
        a,b=params(torch.float64,ones,bias)
        c,d=params(torch.float64,ones,bias)
        base=FactorialHead(torch,a,b,a.detach().clone(),role=f"{mode}-physical",**cfg)
        anchored=FactorialHead(torch,c,d,c.detach().clone(),role=f"{mode}-anchored",**cfg)
        step(base,gw,gc,mu)
        step(anchored,gw,gc,mu)
        assert torch.equal(bits(base.weight),bits(anchored.weight))
        expected=float(2*Fraction(3,1000)*Fraction(1,100))
        assert abs(float(anchored.bias.detach()-base.bias.detach())-expected)<1e-15
        outs[mode]=float(base.bias.detach())
    assert abs(outs["invariant"]-outs["centered"])>.001
    print(json.dumps({"generated_only":True,"invariant_exact_steps":cases,
                      "exact_moment_arrays_checked":5,"anchored_forcing_isolated":True,
                      "preconditioner_changes_effective_bias_without_anchored_decay":True},sort_keys=True))


if __name__=="__main__":
    main()
