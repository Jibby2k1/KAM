"""Generated-only checks of direction, signed fit, selection, replay, and clipping."""
import numpy as np
from scipy.special import expit
from direction import (learn, project, predict, data, train, calibrate, optimum,
                       grouped, select, RULES, GRID, DIRECTIONS)


def fixture(seed=0):
    rng=np.random.default_rng(seed)
    o=rng.normal(-1.,1.,500)
    logits=dict(O=o,F=o+.3+.2*o+.7*np.cos(3*o),S=o+.27*np.sin(4*o))
    pars,r=learn(logits)
    g=expit(o)
    w=g*(1-g)
    for k in ("residual","shuffled_fit","permuted"):
        u=g-w*r[k]
        np.testing.assert_allclose([u.mean(),u@o],[g.mean(),g@o],rtol=1e-12)
    np.testing.assert_allclose(project(o,w,logits["F"]+5-3*o)[1],r["residual"],atol=1e-12)
    assert project(o,w,2*o+1)[0]["scale"]==0
    vec,clip=predict(logits,pars,r["residual"],"diagnostic")
    for k in ("residual","slope","shuffled_fit"):
        np.testing.assert_allclose(r[k],vec[k],atol=1e-12)
    shifted=dict(logits,F=logits["F"]+100)
    assert predict(shifted,pars,r["residual"],"apnic")[1]["residual"]==1
    host=np.arange(len(o))%31
    hit=np.random.default_rng(81).random(len(o))<.42
    t=dict(host=host,p=np.full_like(o,.05),copy=hit*.18,hit=hit)
    tfit=dict(p=t["p"],copy=(r["residual"]<0)*.2)
    fits=train(tfit,o,r)
    choices=calibrate(tfit,o,r,fits)
    assert choices["residual"]["selected"]==-1
    tcal=dict(p=t["p"],copy=(r["residual"]>=0)*.2)
    reject=calibrate(tcal,o,r,fits)["residual"]
    assert reject["selected"]==0 and reject["rejected"]
    assert select(fits["residual"],dict(gains=[0.]+[9e-14]*4,scores=[0.]*5))["rejected"]
    prior=dict(counts=np.bincount(host).tolist(),arms={})
    for k,key in RULES.items():
        b=expit(logits[k])
        loss=-np.log((1-b)*t["p"]+b*t["copy"])
        prior["arms"][key]={m:np.bincount(host,weights=x).tolist()
                              for m,x in dict(nll=loss,hit=hit*loss,gate=b).items()}
    out=grouped(t,logits,vec,clip,choices,prior)
    for k in DIRECTIONS:
        u=g+choices[k]["selected"]*w*vec[k]
        ref=-np.log((1-u)*t["p"]+u*t["copy"])
        np.testing.assert_allclose(out["arms"][k]["nll"],np.bincount(host,weights=ref))
    q,a=data(t,o,vec["residual"])
    for x,curve in zip(GRID,out["curve"]):
        u=g+x*w*vec["residual"]
        np.testing.assert_allclose(sum(curve),np.log(((1-u)*t["p"]+u*t["copy"])/q).sum(),atol=1.e-11)
    return choices,out


if __name__=="__main__":
    assert __debug__
    for a,v in (([0.,0.],0.),([-.3,0.],-1.),([.4,0.],1.),([-.2,.3],5./6),([-.1,.1],0.)):
        assert abs(optimum(np.array(a))-v)<1e-13
    fixture()
    print("Direction checks passed.")
