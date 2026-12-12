"""One fitted coefficient per fixed direction. All train transforms precede scoring."""
import numpy as np
from scipy.special import expit

RULES={"O":"ols","F":"fisher","S":"shuffled"}
ROLES=("diagnostic","apnic","datacite")
DIRECTIONS=("residual","intercept","slope","shuffled_fit","permuted")
SCALES=(0.,.25,.5,.75,1.)
GRID=np.linspace(-1.,1.,21)
RNG=dict(zip(("calibrate",*ROLES),range(731959,731963)))
REPLAY={"ordinary":"O","fisher":"F","shuffled":"S"}


def project(o,w,d):
    X=np.column_stack((np.ones(len(o)),o))
    s=np.sqrt(w)
    b,_,rank,_=np.linalg.lstsq(s[:,None]*X,s*d,rcond=1e-12)
    assert rank==2
    raw=d-X@b
    m=float(np.max(abs(raw)))
    scale=m if m>=1e-12 else 0.
    r=raw/m if scale else np.zeros_like(raw)
    moments=(X.T@(w*r))/len(r)
    assert np.max(abs(moments))<1e-10
    return dict(beta=b.tolist(),scale=scale,orthogonality=moments.tolist(),
                rms=float(np.sqrt(np.mean(r*r)))),r


def learn(logits):
    o=logits["O"]
    g=expit(o)
    w=g*(1-g)
    assert np.all(w>0)
    coef={}
    vec={}
    for k,j in (("residual","F"),("shuffled_fit","S")):
        coef[k],vec[k]=project(o,w,logits[j]-o)
    draw=np.random.Generator(np.random.PCG64(731958)).permutation(vec["residual"])
    coef["permuted"],vec["permuted"]=project(o,w,draw)
    mu=float(np.average(o,weights=w))
    m=float(np.max(abs(o-mu)))
    assert m>1e-12
    coef["slope"]=dict(beta=[mu,0.],scale=m)
    vec["slope"]=(o-mu)/m
    vec["intercept"]=np.ones_like(o)
    return coef,vec


def predict(logits,coef,fit_residual,role):
    o=logits["O"]
    X=np.column_stack((np.ones(len(o)),o))
    r={"intercept":np.ones_like(o)}
    clipped={"intercept":0.}
    draws=np.random.Generator(np.random.PCG64(RNG[role])).choice(fit_residual,size=len(o),replace=True)
    for key,d in (("residual",logits["F"]-o),("shuffled_fit",logits["S"]-o),
                  ("permuted",draws),("slope",o)):
        z=coef[key]
        u=(d-X@np.asarray(z["beta"]))/z["scale"] if z["scale"] else np.zeros_like(o)
        r[key]=np.clip(u,-1.,1.)
        clipped[key]=float((abs(u)>1).mean())
    return r,clipped


def data(t,o,r):
    g=expit(o)
    w=g*(1-g)
    p,c=t["p"],t["copy"]
    q=(1-g)*p+g*c
    assert np.all((p>0)&(c>=0)&(q>0)&(g>0)&(g<1)) and np.all(abs(r)<=1.)
    a=r*(g*c/q-g)
    assert np.all(abs(a)<1)
    np.testing.assert_allclose(a,w*r*(c-p)/q,atol=1e-11,rtol=1e-11)
    return q,a


def optimum(a):
    """Solve the scalar concave objective, including both boundaries."""
    assert np.isfinite(a).all() and np.all(abs(a)<1)
    if not np.any(a):
        return 0.
    def derivative(x):
        return float(np.mean(a/(1+x*a)))
    if derivative(-1.)<=0:
        return -1.
    if derivative(1.)>=0:
        return 1.
    low,high=-1.,1.
    for _ in range(68):
        mid=(low+high)/2.
        v=derivative(mid)
        if v==0.:
            return mid
        if v>0:
            low=mid
        else:
            high=mid
    return (low+high)/2.


def summary(t,o,r,gamma):
    q,a=data(t,o,r)
    levels=[float(np.mean(np.log1p(a*(s*gamma)))) for s in SCALES]
    base=float(np.mean(np.log(q)))
    return dict(slope=float(a.mean()),curvature=float(-np.mean(a*a)),base=base,
                gains=levels,scores=[base+v for v in levels])


def select(fit,cal):
    best=max(cal["gains"])
    i=next(k for k,h in enumerate(cal["gains"]) if h>=best-1.e-13)
    gamma=fit["gamma"]
    return dict(fit=fit,calibration=cal,shrinkage=SCALES[i],selected=SCALES[i]*gamma,
                selected_fit_log_score=fit["scores"][i],selected_cal_log_score=cal["scores"][i],
                rejected=bool(i==0 or gamma==0.))


def train(t,o,vectors):
    fits={}
    for k in DIRECTIONS:
        _,a=data(t,o,vectors[k])
        gamma=optimum(a)
        out=summary(t,o,vectors[k],gamma)
        assert out["gains"][-1]>=max(out["gains"])-1e-12
        if abs(out["slope"])>1.e-12:
            assert out["slope"]*gamma>0
        fits[k]=dict(**out,gamma=gamma,fitted_log_score=out["scores"][-1])
    return fits


def calibrate(t,o,vectors,fits):
    return {k:select(fits[k],summary(t,o,vectors[k],fits[k]["gamma"])) for k in DIRECTIONS}


def grouped(t,logits,vectors,clip,choices,prior):
    ids,y=t["host"],t["hit"]
    assert np.array_equal(y,t["copy"]>0) and y.dtype==np.bool_
    n=np.bincount(ids)
    assert n.tolist()==prior["counts"] and min(n)>0
    def acc(x):
        return np.bincount(ids,weights=x).tolist()
    arms={}
    def store(name,g,loss):
        assert np.isfinite(loss).all() and np.all((g>0)&(g<1))
        expected=-np.log((1-g)*t["p"]+g*t["copy"])
        np.testing.assert_allclose(loss,expected,atol=2e-9,rtol=0.)
        arms[name]=dict(nll=acc(loss),hit=acc(y*loss),miss=acc((~y)*loss),gate=acc(g))
    for label,r in REPLAY.items():
        g=expit(logits[r])
        store(label,g,-np.log((1-g)*t["p"]+g*t["copy"]))
        ref=prior["arms"][RULES[r]]
        for k in ("nll","hit","gate"):
            np.testing.assert_allclose(arms[label][k],ref[k],atol=1e-7,rtol=0.)
    o=logits["O"]
    g=expit(o)
    w=g*(1-g)
    for k in DIRECTIONS:
        r=vectors[k]
        q,a=data(t,o,r)
        def evaluate(label,x):
            u=g+x*w*r
            assert np.all((g*g-1e-14<=u)&(u<=1-(1-g)**2+1e-14))
            store(label,u,-np.log(q)-np.log1p(x*a))
        evaluate(k,choices[k]["selected"])
        if k=="residual":
            evaluate("unshrunk",choices[k]["fit"]["gamma"])
            evaluate("reverse",-1.)
            evaluate("positive",1.)
            curve=[acc(np.log1p(x*a)) for x in GRID]
            slope=acc(a)
    return dict(counts=n.tolist(),hits=acc(y),arms=arms,curve=curve,slope=slope,clip=clip)
