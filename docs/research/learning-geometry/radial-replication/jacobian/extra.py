import numpy as np
import torch as t
from calibration import forward
from measure import observe

@t.no_grad()
def gram(m,probe,dev):
    # Representation geometry on a fixed development probe, never test inputs.
    rows=[]
    def record(block,args,out):
        h=out[:,[19,59,99,139]].flatten(0,1).double()
        h=h-h.mean(0)
        a=h@h.T
        rows.append((a/a.norm()).cpu().numpy())
    handles=[b.register_forward_hook(record) for b in m.body[:2]]
    try:forward(m,probe,dev[0][:8],dev[1][:8])
    finally:
        for h in handles:h.remove()
    assert len(rows)==2
    return np.stack(rows)

@t.no_grad()
def fixed(m,probe,panels,beta):
    result=[]
    for u,a in panels:
        for x,mask in zip(u.split(32),a.split(32)):
            z=forward(m,probe,x,mask)[1].double()*beta
            y=x[:,1:,None]
            result.append((z.logsumexp(-1)-z.gather(-1,y).squeeze(-1)).mean(1))
    return t.cat(result).cpu().numpy()

@t.no_grad()
def extra(m,probe,dev,panels,rare,source,bag):
    beta=bag['dev2048'][0]
    for b in m.body[:2]:b.patch='clamp' if source[0]=='s' else 'open'
    bag['altdev'],bag['alt'],_=observe(m,probe,dev,panels,None,rare)
    if source=='ss':
        bag['both']=fixed(m,probe,panels,beta)
        for b in m.body[:2]:b.patch='sham'
        bag['bothsham']=fixed(m,probe,panels,beta)
    for b in m.body[:2]:b.patch=None
    np.testing.assert_allclose(fixed(m,probe,panels,beta),bag['score2048'][:,1],rtol=0,atol=1e-10)
