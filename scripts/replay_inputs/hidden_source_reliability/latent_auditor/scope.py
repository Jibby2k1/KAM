"""Measure exact factual value of disclosing the latent auditor type."""
from argparse import ArgumentParser
from pathlib import Path
import json

import numpy as np

from auditor import E, HIDDEN, R, forecast
from conditioned import hold_panel


def bernoulli_entropy(p):
    return -p*np.log(p)-(1-p)*np.log1p(-p)


def oracle_info(panel, paired, copy_error):
    b=.5+.3*panel["badges"]
    w=np.prod(np.where(HIDDEN[:, :2][None,:,:],b[:,None,:],1-b[:,None,:]),2)
    mass=np.broadcast_to(w[:,:,None]*.25,(*w.shape,2)).copy()
    h=panel["hazard"][:,None,None]
    q_ref, p_ref=forecast(panel,paired,copy_error)
    vg=[]
    for i,key in enumerate(zip(*(panel[k].T for k in ("source","report","audit","audit_seen","first","second")),strict=True)):
        speaker, report, audited, seen, y1, y2=key
        correct=R[:,audited].T
        l1=np.where(y1[:,None],1-E,E)
        l2=np.where(y2[:,None],1-E,E)
        first=correct*l1+(1-correct)*(1-l1)
        second=correct*l2+(1-correct)*(1-l2)
        if paired:
            independent=correct*l1*l2+(1-correct)*(1-l1)*(1-l2)
            likelihood=(1-copy_error)*independent+copy_error*(y1==y2)[:,None]*first
        else:
            likelihood=first*second
        mass*=np.where(seen[:,None],likelihood,1.)[:,:,None]
        r=R[:,speaker].T
        mask=(report[:,None]==np.arange(2)[None,:])[:,None,:]
        mass*=np.where(mask,r[:,:,None],1-r[:,:,None])
        mass/=mass.sum((1,2),keepdims=True)
        mass=mass*(1-h)+mass[...,::-1]*h
        type_weights=np.stack([mass[:,HIDDEN[:,2]==t].sum((1,2)) for t in (0,1)],axis=1)
        positives=np.stack([mass[:,HIDDEN[:,2]==t,1].sum(1) for t in (0,1)],axis=1)
        p=positives/type_weights
        q=positives.sum(1)
        np.testing.assert_allclose(q,q_ref[:,i],rtol=0,atol=2e-14)
        np.testing.assert_allclose(type_weights[:,1],p_ref[:,i],rtol=0,atol=2e-14)
        result=bernoulli_entropy(q)-(bernoulli_entropy(p)*type_weights).sum(1)
        assert np.all(result>=-3e-15)
        vg.append(result)
    return np.stack(vg,axis=1)


def interval(x,rng):
    obs=x.mean(1)
    sample=rng.integers(len(obs),size=(10000,len(obs)))
    return {"mean":float(obs.mean()),"history_95_interval":np.quantile(obs[sample].mean(1),[.025,.975]).tolist()}


if __name__=="__main__":
    p=ArgumentParser(description=__doc__)
    p.add_argument("output",type=Path)
    a=p.parse_args()
    rng=np.random.default_rng(289431)
    d={}
    for name,panel in hold_panel().items():
        v=oracle_info(panel,name!="separate",.52 if name=="correlated" else 0.)
        d[name]={"all":interval(v,rng),"second_half":interval(v[:,v.shape[1]//2:],rng),
                 "fraction_predicted_gain_above_point01":float((v>.01).mean())}
    a.output.write_text(json.dumps(d,sort_keys=True,allow_nan=False)+"\n")
