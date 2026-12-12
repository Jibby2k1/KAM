"""Reconstruct the simple gate directly from prefix probabilities and frozen parameters."""
import torch
import numpy as np

def standalone(native,c,alpha,bank):
    # No learned conditional, support descriptors, target identity or hit flag supplied.
    S=c>0
    b=(S*native).sum(1)
    outside=(~S)*native
    u=outside.sum(1)
    norm=lambda x,z:x/torch.where(z>0,z,1.)[:,None]
    pin=norm(native*S,b)
    pout=norm(outside,u)
    H=lambda r:torch.special.entr(r).sum(1)
    s=b+(1-b)*alpha
    valid=S.any(1)&(~S).any(1)
    z=torch.logit(torch.where(valid,s,.5))
    knots=c.new_tensor([-3.,-1.5,-.5,.5,1.5,3.])
    stock=norm(((1-alpha[:,None])*native+alpha[:,None]*c)*S,s)
    TV=lambda r:.5*abs(r-pin).sum(1)
    pairs={'vote':(H(c),TV(c)),'stock':(H(stock),TV(stock)),
           'peak':(c.max(1).values,(c*c).sum(1)),'blank':(b*0,b*0)}
    fore={}
    for k,(h,t) in pairs.items():
        p=bank[k]['params']; head=p['heads']['raw']
        assert bank[k]['kind']==k
        X=torch.column_stack((z,(z[:,None]-knots).clamp_min(0),
              torch.logit(torch.where(valid,b,.5)),S.sum(1).double().clamp_min(1.).log(),H(pin),h,t,H(pout)))
        cols=np.r_[0:7,13:19]
        w=c.new_tensor(head['beta'])
        mean=c.new_tensor(np.array(p['stats']['mean'])[cols])
        sd=c.new_tensor(np.array(p['stats']['scale'])[cols])
        shift=(w[0]+((X-mean)/sd)@w[1:]).clamp(-8,8)
        g=torch.where(valid,torch.sigmoid(torch.logit(torch.where(valid,alpha,.5))+
                                         head['strength']*shift),alpha)
        assert torch.isfinite(g).all()
        q=(1.-g[:,None])*native+g[:,None]*c
        assert float((q.sum(1)-1).abs().max())<1e-10
        fore[k]=q
    return fore
