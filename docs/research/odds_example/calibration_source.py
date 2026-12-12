"""Exact finite source and finite-sample fitting of a one-column interaction."""
from hashlib import sha256
from itertools import product
import json

import numpy as np
import torch
from types import SimpleNamespace

from membership import train,predict,SEEDS
from solver import sigmoid
from token_law import prepare

RANGE=(-2,-1,1,2)
DELTA=1.3


def encode():
    z,w,u=np.array(list(product(RANGE,(-1,1),RANGE)),float).T
    t=lambda x:torch.as_tensor(x,dtype=torch.double)
    def pair(m,l):
        a=sigmoid(l)
        return np.column_stack((m*a,m*(1-a)))
    native_mass=sigmoid(z+.75*w)
    stock_mass=sigmoid(z)
    native=t(np.column_stack((pair(native_mass,.7*u),pair(1-native_mass,.1*u))))
    stock=t(np.column_stack((pair(stock_mass,-.2*u),pair(1-stock_mass,.5*u))))
    support=torch.zeros_like(native,dtype=torch.bool)
    support[:,:2]=True
    i,j=support.nonzero(as_tuple=True)
    corrected=t(pair(native_mass,.2+.3*u))[i,j]
    obj=SimpleNamespace(support=support,row=i,token=j,native_dist=native,stock_dist=stock,
        mass=(native*support).sum(1),stock_in=(stock*support).sum(1),stock_out=(stock*~support).sum(1),
        corrected=corrected,features=torch.zeros(len(i),6))
    out=prepare(obj,torch.zeros(6,dtype=torch.double))
    x=out['x'].numpy()
    assert np.max(np.abs(z-out['z'].numpy()))<1e-12
    assert np.max(np.abs(x[:,0]-z-.75*w))<1e-12
    assert all(np.max(np.ptp(x[u==s,1:],axis=0))<1e-12 for s in RANGE)
    x=x.round(10)
    assert all(np.max(np.ptp(x[u==s,1:],axis=0))==0 for s in RANGE)
    interaction=x.copy()
    interaction[:,0]=np.sign(z)*(x[:,0]-z)
    np.testing.assert_array_equal(interaction[:,0],.75*np.sign(z)*w)
    return z,w,u,{'additive':x,'product':interaction}

def fit_all(z,w,designs):
    truth=sigmoid(z+DELTA*np.sign(z)*w)
    all_params={}
    for seed in SEEDS:
        rng=np.random.default_rng(seed)
        def sample(n,hosts):
            idx=rng.integers(0,len(z),n)
            return idx,rng.random(n)<truth[idx],np.arange(n)%hosts
        fit,cal=sample(32768,128),sample(8192,64)
        all_params[seed]={}
        for key,x in designs.items():
            def tape(rows):
                i,y,g=rows
                return z[i],x[i],y,g
            params=train(tape(fit),tape(cal))
            assert params['heads']['geometry']['dimensions']==14
            all_params[seed][key]=params
    contents=json.dumps(all_params,sort_keys=True,allow_nan=False,indent=2)+'\n'
    return json.loads(contents),sha256(contents.encode()).hexdigest()

def ce(truth,logit):
    return np.logaddexp(0,logit)-truth*logit

def kl(truth,p):
    return truth*(np.log(truth)-np.log(p))+(1-truth)*(np.log1p(-truth)-np.log1p(-p))

def evaluate(z,w,u,designs,fit,coef,mix):
    weights=np.array([mix[RANGE.index(v)]/8 for v in z])
    assert abs(sum(weights)-1.)<1e-14
    logits=z+coef*np.sign(z)*w
    truth=sigmoid(logits)
    small=.5*(sigmoid(z+coef)+sigmoid(z-coef))
    h_big=float(weights@ce(truth,logits))
    h_small=float(weights@ce(small,np.log(small/(1-small))))
    info=float(weights@kl(truth,small))
    gap=abs(h_small-h_big-info)
    # The exact signed product and a(Z) are accessible analytic baselines.
    assert abs(weights@ce(truth,z+coef/.75*designs['product'][:,0])-h_big)<1e-12
    base=weights@ce(truth,z)
    base_regret=weights@kl(small,sigmoid(z))
    rows={}
    for seed in SEEDS:
        row={}
        for key,x in designs.items():
            predicted=predict(z,x,fit[str(seed)][key])
            for name,logit in predicted.items():
                risk=float(weights@ce(truth,logit))
                regret=float(weights@kl(truth,sigmoid(logit)))
                gap=max(gap,abs(risk-h_big-regret),abs((base-risk)-(info+base_regret-regret)))
                additive=key=='additive' or name in ('combined','affine','intercept','spline8','spline14','without_odds')
                if additive:
                    # The interaction is not available in these columns at this source.
                    # A clipped residual may be nonlinear. Check the actual fitted
                    # logits have remained in the affine region.
                    assert np.max(np.abs(logit-z))<8-1e-10
                    gap=max(gap,abs(risk-weights@ce(small,logit)))
                    assert risk>=h_small-1e-10
                row[key+'_'+name]=dict(risk=risk,regret=regret,over_small=h_small-risk)
        row['gain']=row['additive_geometry']['risk']-row['product_geometry']['risk']
        rows[seed]=row
    assert gap<1e-10
    return dict(target_delta=coef,weights=mix,entropy_full=h_big,entropy_stock_features=h_small,
        conditional_information=info,raw_stock_risk=base,raw_stock_regret=base_regret,
        max_error=gap,by_seed=rows)

def simulate():
    torch.set_num_threads(1)
    z,w,u,designs=encode()
    fit,seal=fit_all(z,w,designs)
    uniform=[.25]*4
    studies={'original':(DELTA,uniform),'mixture':(DELTA,[.1,.4,.4,.1]),
             'reversal':(-DELTA,uniform),'null':(0.,uniform)}
    out={key:evaluate(z,w,u,designs,fit,*spec) for key,spec in studies.items()}
    assert abs(out['original']['conditional_information']-out['reversal']['conditional_information'])<1e-10
    gates={}
    for key,r in out.items():
        gains=[v['gain'] for v in r['by_seed'].values()]
        print(key,'information',round(1000*r['conditional_information'],3),'gains',
              [round(1000*g,3) for g in gains])
        if key in ('original','mixture'):
            gates[key]=bool(min(gains)>=.90*r['conditional_information'])
        if key=='reversal':
            gates[key]=bool(max(gains)<0.)
    return dict(seeds=SEEDS,parameters=seal,source=out,gates=gates,passes=all(gates.values()))
