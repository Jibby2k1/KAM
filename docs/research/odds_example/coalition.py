"""Fit all nested feature sets with one common spline and frozen reference."""
import numpy as np
from membership import standard,predict
from solver import fit,nll,STRENGTHS
from membership import ARMS as STOCK, FEATURES

SETS=tuple(f'mask{m:02d}' for m in range(64))
ARMS=(*STOCK,*SETS,'gap')

def features(z,x,params):
    common=standard(z,x,params['base']['stats'])
    return np.column_stack((common[:,:8],common[:,14:],(x[:,2]-x[:,3]-params['center'])/params['scale']))

def cols(k):
    return [*range(8)]+([14] if k=='gap' else [8+j for j in range(6) if int(k[4:])&(1<<j)])

def fit_sets(train,cal,base):
    z,x,y,_=train
    zc,xc,yc,_=cal
    v=x[:,2]-x[:,3]
    params=dict(base=base,center=float(v.mean()),scale=max(float(v.std()),1e-6),fits={})
    a=features(z,x,params)
    b=features(zc,xc,params)
    for k in (*SETS,'gap'):
        d=cols(k)
        beta=fit(z,a[:,d],y)
        change=np.clip(b[:,d]@beta,-8,8)
        risks=[float(nll(zc+w*change,yc).mean()) for w in STRENGTHS]
        params['fits'][k]=dict(beta=beta.tolist(),strength=STRENGTHS[int(np.argmin(risks))],risks=risks)
    return params

def logits(z,x,params):
    d=features(z,x,params)
    ref=predict(z,x,params['base'])
    M=np.zeros((15,65))
    scale=[]
    for j,k in enumerate((*SETS,'gap')):
        rec=params['fits'][k]
        M[cols(k),j]=rec['beta']
        scale.append(rec['strength'])
    v=z[:,None]+np.array(scale)*np.clip(d@M,-8,8)
    ref.update({k:v[:,j] for j,k in enumerate((*SETS,'gap'))})
    for k,name in ((0,'spline8'),(1,'odds_only'),(62,'without_odds'),(63,'geometry')):
        assert np.max(np.abs(ref[SETS[k]]-ref[name]))<1.e-8
    return ref
