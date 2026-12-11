"""Check derivatives against an explicit categorical distribution and test exact KL."""
from types import SimpleNamespace
import json
import torch
from metric import Batch, Heads, SOLVES, TOL


def run():
    torch.use_deterministic_algorithms(True)
    torch.manual_seed(7309)
    n, width = 17, 11
    logits = torch.randn(n,width,dtype=torch.float64)
    native = logits.softmax(1)
    support = torch.rand(n,width) > .45
    support[0], support[1], support[2,1:] = False, True, False
    support[2,0] = True
    rows, ids = support.nonzero(as_tuple=True)
    x = torch.randn(n,width,6,dtype=torch.float64)
    x[:,:,3] = x[:,:,2] * 2
    gold = torch.randint(width,(n,))
    hit = support[torch.arange(n),gold]
    mass = (support*native).sum(1)
    location = torch.zeros_like(support,dtype=torch.long)
    location[support] = torch.arange(len(rows))
    base = native[torch.arange(n),gold]
    panel = SimpleNamespace(mass=mass, row=rows, features=x[support], hit=hit,
                            corrected=native[support], native=base, gold_base=base,
                            gold_index=location[torch.arange(n),gold])
    def explicit(theta):
        u = torch.where(support, native * (x @ theta).exp(), 0.)
        return torch.where(support, u * (mass / u.sum(1).clamp_min(1e-50))[:,None], native)
    theta = torch.randn(6, dtype=torch.float64,requires_grad=True) / 8
    old = explicit(theta).detach()
    batch = Batch(panel)
    test = batch.gold(theta)
    torch.testing.assert_close(test,old[torch.arange(n),gold],rtol=0,atol=1e-14)
    assert torch.equal(test[~hit],base[~hit])
    def kl(t):
        return (old*(old.log()-explicit(t).log())).sum(1).mean()
    q = batch.conditional(theta)
    g, f = batch.geometry(q)
    grad, = torch.autograd.grad(-explicit(theta)[torch.arange(n),gold].log().mean(),theta)
    hess = torch.autograd.functional.hessian(kl,theta)
    torch.testing.assert_close(g,grad,rtol=0,atol=1e-12)
    torch.testing.assert_close(f,hess,rtol=0,atol=1e-12)
    step = torch.randn_like(theta)/8
    torch.testing.assert_close(batch.movement(q,step)(1.),kl(theta+step),rtol=0,atol=1e-12)
    heads = Heads('cpu')
    reference = torch.zeros(6,dtype=torch.float64,requires_grad=True)
    optimizer = torch.optim.Adam([reference],lr=.03)
    errors = []
    for _ in range(16):
        optimizer.zero_grad()
        (-explicit(reference)[torch.arange(n),gold].log().mean()).backward()
        optimizer.step()
        result = heads.step(batch)
        torch.testing.assert_close(reference,heads.theta['adam03'],rtol=0,atol=1e-12)
        errors.extend(abs(result[k]/result['adam03'] - 1) for k in SOLVES)
    assert max(errors) < TOL
    return {'fisher_max_abs_error':float((f.detach()-hess).abs().max()),
            'max_relative_kl_error':max(errors),'native_misses_equal':True,
            'adam_replay_steps':16,'degenerate_support':True}


if __name__ == '__main__':
    print(json.dumps(run(),indent=2,allow_nan=False))
