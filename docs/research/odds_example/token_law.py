"""Disjoint normalized token conditionals. Target IDs are accepted only by score()."""
import numpy as np
import torch
from products import predict, ARMS

def scatter(value, rows, count):
    return value.new_zeros((count, *value.shape[1:])).index_add(0, rows, value)


def tilted(prob, shift, row, n):
    """Return conditional probabilities and log normalizers, including empty rows."""
    maxima = shift.new_full((n,), -torch.inf).scatter_reduce_(0, row, shift, reduce='amax')
    maxima = torch.where(torch.isfinite(maxima), maxima, 0.)
    value = prob * torch.exp(shift - maxima[row])
    totals = scatter(value, row, n)
    return value / totals[row], maxima + torch.where(totals > 0, totals, 1.).log()





def entropy(p):
    return -p*p.clamp_min(torch.finfo(p.dtype).tiny).log()

def logodds(a,b,valid):
    return torch.where(valid,a,1.).log()-torch.where(valid,b,1.).log()

def prepare(panel,theta):
    # Neither a gold probability nor the true hit mask is referenced here.
    support=panel.support
    i,j=panel.row,panel.token
    n=len(panel.mass)
    valid=support.any(1)&(~support).any(1)
    outside_mass=(panel.native_dist*(~support)).sum(1)
    u,v=panel.stock_in,panel.stock_out
    assert torch.equal(u>0,support.any(1)) and torch.equal(v>0,(~support).any(1))
    assert torch.equal(panel.mass>0,u>0) and torch.equal(outside_mass>0,v>0)
    assert ((u+v)>0).all()
    z=logodds(u,v,valid)
    prev=panel.native_dist[i,j]/panel.mass[i]
    inside=tilted(panel.corrected/panel.mass[i],panel.features[:,:6].double()@theta,i,n)[0]
    outside=(panel.stock_dist.double()*(~support))/torch.where(v>0,v,1.)[:,None]
    x=torch.column_stack((logodds(panel.mass,outside_mass,valid),
        support.sum(1).double().clamp_min(1.).log(),scatter(entropy(prev),i,n),
        scatter(entropy(inside),i,n),.5*scatter((inside-prev).abs(),i,n),entropy(outside).sum(1)))
    conditional=outside
    conditional[i,j]=inside
    totals=torch.stack(((conditional*support).sum(1),(conditional*(~support)).sum(1)),1)
    err=float((totals-torch.stack((u>0,v>0),1).double()).abs().max())
    assert err<1.e-10 and torch.isfinite(x).all() and torch.isfinite(z).all()
    assert torch.isfinite(conditional).all() and (conditional>=0).all()
    return dict(x=x,z=z,valid=valid,hit_possible=u>0,support=support,conditional=conditional,
                totals=totals,normalization=err)


def prefix_hash(lx,valid):
    # Hash only tokens preceding the forecast position. Use a fixed integer
    # avalanche on a bounded 31-bit state and no target or window metadata.
    i,j=valid.nonzero(as_tuple=True)
    lag=torch.arange(8,0,-1,device=lx.device)[None,:]
    at=j[:,None]-lag
    context=torch.where(at>=0,lx[i[:,None],at.clamp_min(0)],-1).cpu().numpy().astype(np.int64)
    state=np.full(len(i),701911,np.int64)
    for k in range(8):
        state=((state^(context[:,k]+3))*16777619)&0x7fffffff
    state=((state^(state>>15))*0x45d9f3b)&0x7fffffff
    return np.where(state>0x3fffffff,1.,-1.)

def forecasts(data,params,r):
    logits,shifts,err=predict(data['z'].cpu().numpy(),data['x'].cpu().numpy(),r,params)
    odds=torch.as_tensor(np.stack([logits[a] for a in ARMS]),device=data['z'].device)
    m=torch.where(data['valid'],torch.sigmoid(odds),data['hit_possible'].double())
    b=torch.where(data['valid'],torch.sigmoid(-odds),(~data['hit_possible']).double())
    assert torch.isfinite(odds).all()
    totals=data['totals']
    error=float((m*totals[:,0]+b*totals[:,1]-1.).abs().max())
    assert error<1.e-10
    return m,b,error,odds,shifts,err

def score(data,forecasts,labels):
    i=torch.arange(len(labels),device=labels.device)
    hit=data['support'][i,labels]
    m,b,_,odds,_,_=forecasts
    # Evaluate the signed event loss via logaddexp to retain very small tails.
    signed=torch.where(hit,-odds,odds)
    binary=torch.where(data['valid'],torch.logaddexp(signed,torch.zeros_like(signed)),0.)
    conditional=data['conditional'][i,labels]
    assert (conditional>0).all()
    token=binary-conditional.log()
    event=torch.where(hit,m,b)
    target=conditional*event
    stable=(target>1e-100)
    assert (stable.any()) and torch.isfinite(token).all()
    err=max(float(((token[0]-token)-(binary[0]-binary)).abs().max()),
            float((target[stable].log()+token[stable]).abs().max()))
    assert err<1e-10
    return hit,token,binary,(m-hit.double()).square(),err
