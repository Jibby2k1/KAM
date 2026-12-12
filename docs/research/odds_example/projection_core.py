"""Batched closest mixture and gold-independent token forecasts."""
import torch
import numpy as np
from token_law import prepare, scatter
from membership import predict

ARMS=('geometry','projected','combined')


def project(p,q,S,i,j,valid):
    count=len(p)
    pin=p[i,j]
    qin=q[i,j]
    outside=~S
    po=(p*outside).sum(1)
    qo=(q*outside).sum(1)
    lo,hi=torch.zeros_like(po),torch.ones_like(po)
    assert p.dtype==q.dtype==torch.float64
    for _ in range(52):
        mid=(lo+hi)*.5
        excess=scatter((mid[i]*pin-qin).clamp_min(0.),i,count)
        under=mid*po+excess<=qo
        lo,hi=torch.where(under,mid,lo),torch.where(under,hi,mid)
    z=torch.where(valid,(lo+hi)*.5,0.)
    vin=torch.maximum(z[i]*pin,qin)
    v=z[:,None]*p
    v[i,j]=vin
    v[~valid]=q[~valid]
    extra=vin-z[i]*pin
    residual=scatter(extra,i,count)
    ok=torch.where(valid,(residual+z-1.).abs(),0.)
    # At this z, clipping v again yields v and normalization gives the same root.
    fixed=(torch.maximum(vin,z[i]*pin)-vin).abs()
    feasible=ok.max()
    if len(i):
        feasible=torch.maximum(feasible,fixed.max())
        assert (extra>=0).all()
    rise=scatter(vin-qin,i,count)
    root=torch.where(valid,(rise+z*po-qo).abs(),0.)
    return v,z,rise,float(feasible),float(root.max())


def outside_stats(p,q,S,valid):
    po=p*(~S)
    qo=q*(~S)
    po/=po.sum(1,keepdim=True).clamp_min(1e-300)
    qo/=qo.sum(1,keepdim=True).clamp_min(1e-300)
    return torch.where(valid,.5*(po-qo).abs().sum(1),0.)


def forecast(panel,theta,params,recheck=False):
    data=prepare(panel,theta)
    S,d,valid=data['support'],data['conditional'],data['valid']
    p=panel.native_dist
    z=data['z']
    logits=predict(z.cpu().numpy(),data['x'].cpu().numpy(),params)
    n=torch.as_tensor(logits['geometry'],device=z.device)
    assert params['heads']['geometry']['dimensions']==14
    def make(logit):
        a=torch.where(valid,torch.sigmoid(logit),data['hit_possible'].double())
        b=torch.where(valid,torch.sigmoid(-logit),(~data['hit_possible']).double())
        return d*torch.where(S,a[:,None],b[:,None])
    q=make(n)
    stock=make(z)
    i,j=panel.row,panel.token
    v,retained,rise,feasible,root=project(p,q,S,i,j,valid)
    tv=.5*(q-v).abs().sum(1)
    kl=(torch.special.xlogy(q,q)-torch.special.xlogy(q,v)).sum(1)
    outside=outside_stats(p,q,S,valid)
    residuals={'feasible':feasible,'root':root,'conditional_norm':data['normalization'],
       'negative_kl':float((-kl).clamp_min(0.).max()),'tv_minus_rise':float((tv-rise).abs().max()),
       'outside_tv':float(outside.max()),'repeat':0.}
    if recheck:
        second,z2,_,_,_=project(p,v,S,i,j,valid)
        residuals['repeat']=float((v-second).abs().max())
    probs={'geometry':q,'combined':stock,'projected':v}
    mass={}
    for name,a in probs.items():
        assert (a>=0).all() and torch.isfinite(a).all()
        mass[name]=torch.stack(((a*S).sum(1),(a*~S).sum(1)),1)
        residuals[name+'_normalization']=float((mass[name].sum(1)-1).abs().max())
    assert max(residuals.values())<1e-10,residuals
    assert torch.isfinite(kl).all()
    rates=dict(tv=tv,forward_kl=kl.clamp_min(0.),outside_tv=outside,retained=retained,
               tv_gt=(tv>1e-6).double(),kl_gt=(kl>1e-6).double(),outside_gt=(outside>1e-6).double())
    return S,valid,probs,mass,rates,residuals


def score(forecasts,labels):
    S,valid,probs,mass,rates,_=forecasts
    i=torch.arange(len(labels),device=labels.device)
    hit=S[i,labels]
    output={'hit':hit.double(),'miss':(~hit).double(),'all':torch.ones_like(valid,dtype=torch.double),
            'eligible':valid.double()}
    for k,v in rates.items():output[k]=v*valid
    errors=[]
    for name in ARMS:
        target=probs[name][i,labels]
        event=mass[name][i,(~hit).long()]
        assert (target>0).all() and (event>0).all()
        token=-target.log()
        binary=-event.log()
        cond=-(target/event).log()
        errors.append((token-binary-cond).abs().max())
        for metric,arr in [('token',token),('event',binary),('conditional',cond)]:
            key=name+'_'+metric
            output[key]=arr
            output[key+'_hit']=arr*hit
            output[key+'_miss']=arr*(~hit)
    err=float(torch.stack(errors).max())
    assert err<1e-10
    return output,err
