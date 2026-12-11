"""Three independent pieces of a token probability on a known partition."""
import torch
from itertools import product

CODES = tuple(''.join(c) for c in product('01', repeat=3))

def components_gold(hit, full, stock, mass, stock_in, stock_out):
    total = stock_in + stock_out
    assert torch.all(total > 0) and torch.equal(mass > 0, stock_in > 0)
    assert torch.all((mass >= 0) & (mass <= 1))
    event = torch.where(hit, mass, 1 - mass)
    other = torch.where(hit, stock_in, stock_out)
    assert torch.all((event > 0) & (other > 0) & (full > 0) & (stock > 0))
    a, b = (event.log(), (other / total).log())
    c, d = ((full / event).log(), (stock / other).log())
    lg = {'binary':a-b,'inside':torch.where(hit,c-d,0.),'outside':torch.where(hit,0.,c-d),
          'renormalization':-total.log()}
    out = {}
    worst = torch.zeros_like(a)
    for flag in CODES:
        logp = (a if flag[0]=='1' else b) + torch.where(hit, c if flag[1]=='1' else d, c if flag[2]=='1' else d)
        ref = stock.log() + lg['renormalization']
        for bit,key in zip(flag, ('binary','inside','outside')):
            if bit=='1':
                ref=ref+lg[key]
        worst = torch.maximum(worst, (logp-ref).abs())
        out[flag] = -logp
    worst = torch.maximum(worst, (out['111']+full.log()).abs())
    assert worst.max() < 1e-10
    lg['brier_gain'] = (stock_in/total-hit.double()).square() - (mass-hit.double()).square()
    return {**out,**lg}, worst.max().item()
