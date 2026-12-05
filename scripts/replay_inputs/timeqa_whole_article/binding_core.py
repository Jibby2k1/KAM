"""Reuse the same convex mention fit, rejection calibration, and clustered intervals."""
import hashlib

import numpy as np
from scipy.optimize import minimize
from scipy.special import logsumexp, softmax


def stage_hash(root, name):
    return hashlib.sha256((root/f"{name}.npz").read_bytes()).hexdigest()


def fit_head(train):
    include=(train["meta"][:,2]==0)&(train["valid"]&train["gold"]).any(axis=1)
    x,valid,gold=(train[k][include] for k in ("x","valid","gold"))
    targets=(gold&valid).astype(float)
    targets/=targets.sum(axis=1,keepdims=True)
    def loss(w):
        logits=np.where(valid,x@w,-1e4)
        errors=(softmax(logits,axis=1)-targets)/len(x)
        nll=np.mean(logsumexp(logits,axis=1)-(targets*logits).sum(axis=1))
        return nll+0.005*np.dot(w,w),np.einsum("ri,rij->j",errors,x)+0.01*w
    solved=minimize(loss,np.ones(4),method="L-BFGS-B",jac=True,
                    bounds=[(0,None)]*3+[(None,None)],options={"ftol":1e-11,"maxiter":200})
    return solved.x,{"converged":bool(solved.success),"iterations":int(solved.nit),
                     "penalized_loss":float(solved.fun),"training_queries":int(include.sum())}

def choose(scores, cutoff):
    top=scores.argmax(axis=1)
    difference=np.abs(scores[:,0]-scores[:,1])
    if cutoff is None:
        return np.full(len(top),2)
    return np.where((difference>=cutoff)&(difference>0),top,2)


def cutoff(scores,data):
    use=data["meta"][:,2]==0
    scores=scores[use]
    target=data["meta"][use,1]
    margin=np.abs(scores[:,0]-scores[:,1])
    best,threshold=0,None
    for cut in sorted(set(margin[margin>0]),reverse=True):
        pred=choose(scores,cut)
        count=int((pred!=2).sum())
        if ((pred!=2)&(pred!=target)).sum()*10<=len(target) and count>best:
            best,threshold=count,float(cut)
    return threshold

def bootstrap(article,values):
    _,groups=np.unique(article,return_inverse=True)
    n=np.bincount(groups)
    effects=np.bincount(groups,weights=values)
    rng=np.random.default_rng(1713)
    sample=rng.integers(0,len(n),size=(4000,len(n)))
    replay=effects[sample].sum(axis=1)/n[sample].sum(axis=1)
    return {"mean":float(values.mean()),"ci95":np.quantile(replay,[0.025,0.975]).tolist()}
