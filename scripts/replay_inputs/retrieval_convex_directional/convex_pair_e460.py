"""Generated-only analytic dense scoring and small strongly convex fit."""
from dataclasses import dataclass
from math import fsum

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit, logsumexp


RIDGE=.10
TAU=.25
CAP=240
GAP=1e-6
ARMS=('ordinary','all_pairs','swapped','smooth_worst')
DOSES=(.125,.50,2.)


@dataclass(frozen=True)
class Data:
    role: str
    generated_components: tuple[int,...]
    q: np.ndarray
    k: np.ndarray
    gold: np.ndarray

    def __post_init__(self):
        n,w,d=self.k.shape
        if (self.q.shape!=(n,2,d) or self.gold.shape!=(n,2,w) or self.gold.dtype!=np.bool_
            or self.q.dtype!=np.float64 or self.k.dtype!=np.float64 or d!=12 or w!=12 or n<=0
            or len(set(self.generated_components))!=n or not (self.gold.sum(axis=2)>0).all()):
            raise ValueError('e460 exact generated paired input geometry')

    @property
    def exclusive(self):
        left=self.gold[:,0]&~self.gold[:,1]
        right=self.gold[:,1]&~self.gold[:,0]
        if not (left.any(axis=1)&right.any(axis=1)).all():
            raise ValueError('e460 every twin has two nonempty exclusive sets')
        return left,right

    def logits(self,w):
        return 20*np.einsum('nqd,nkd->nqk',self.q+self.q@w,self.k)


def parts(ordinary,contrast,mask,count,arm):
    if arm in ('all_pairs','swapped'):
        sign=1 if arm=='all_pairs' else -1
        x=-sign*contrast
        losses=(np.logaddexp(x,0)*mask).sum(axis=(1,2))/count
        gradients=-sign*expit(x)*mask/count[:,None,None]
    elif arm=='smooth_worst':
        z=np.where(mask,-contrast/TAU,-np.inf)
        partition=logsumexp(z,axis=(1,2))
        worst=TAU*(partition-np.log(count))
        losses=np.logaddexp(worst,0)
        gradients=-expit(worst)[:,None,None]*np.exp(z-partition[:,None,None])
    elif arm=='ordinary':
        losses=np.zeros(len(ordinary))
        gradients=np.zeros_like(contrast)
    else:
        raise ValueError('e460 registered loss')
    return losses,gradients


class Objective:
    def __init__(self,data,arm,dose):
        if data.role!='fit' or (arm=='ordinary' and dose!=0.) or (arm!='ordinary' and dose not in DOSES):
            raise ValueError('e460 fit-only exact dose')
        self.data=data
        self.arm=arm
        self.dose=dose
        self.n,self.w,self.d=data.k.shape
        self.mass=data.gold/data.gold.sum(axis=2,keepdims=True)
        left,right=data.exclusive
        self.mask=left[:,:,None]&right[:,None,:]
        self.count=self.mask.sum(axis=(1,2))

    def fast(self,flat):
        m=flat.reshape(self.d,self.d)
        scores=self.data.logits(m)
        z=logsumexp(scores,axis=2)
        ordinary=(z-np.sum(self.mass*scores,axis=2)).mean()
        ds=(np.exp(scores-z[:,:,None])-self.mass)/(2*self.n)
        d=(scores[:,0]-scores[:,1])/2
        compare=d[:,:,None]-d[:,None,:]
        series,d_aux=parts(self.mass,compare,self.mask,self.count,self.arm)
        aux=series.mean()
        pair=(d_aux.sum(axis=2)-d_aux.sum(axis=1))*(self.dose/(2*self.n))
        ds[:,0]+=pair
        ds[:,1]-=pair
        q=self.data.q.reshape(-1,self.d)
        keys=np.einsum('nqk,nkd->nqd',ds,self.data.k).reshape(-1,self.d)
        grad=20*(q.T@keys).ravel()+RIDGE*flat
        loss=ordinary+self.dose*aux+RIDGE*np.dot(flat,flat)/2
        return float(loss),grad,float(ordinary),float(aux)

    def independent(self,flat):
        w=flat.reshape(self.d,self.d)
        transform=np.eye(self.d)+w
        result=[]
        auxiliary=[]
        grad=np.zeros_like(w)
        left,right=self.data.exclusive
        for q,k,g,a,b in zip(self.data.q,self.data.k,self.data.gold,left,right,strict=True):
            for qi,mask in zip(q,g,strict=True):
                scored=np.array([20*(qi @ transform @ kj) for kj in k])
                shift=float(max(scored))
                exp=np.exp(scored-shift)
                p=exp/exp.sum()
                result.append(float(shift+np.log(exp.sum())-scored[mask].mean()))
                grad+=10*np.outer(qi,(p @ k)-k[mask].mean(axis=0))
            if self.arm=='ordinary':
                continue
            dq=q[0]-q[1]
            keys=[k[i]-k[j] for i in np.flatnonzero(a) for j in np.flatnonzero(b)]
            exact=np.asarray([10*(dq @ transform @ v) for v in keys])
            if self.arm=='smooth_worst':
                sign_score=-exact/TAU
                shifted=np.exp(sign_score-sign_score.max())
                h=TAU*(np.log(shifted.mean())+sign_score.max())
                auxiliary.append(float(np.logaddexp(h,0)))
                slopes=-float(expit(h))*shifted/shifted.sum()
            else:
                sign=1 if self.arm=='all_pairs' else -1
                auxiliary.append(float(np.mean(np.logaddexp(-sign*exact,0))))
                slopes=-sign*expit(-sign*exact)/len(exact)
            for weight,v in zip(slopes,keys,strict=True):
                grad+=10*self.dose*weight*np.outer(dq,v)
        data=fsum(result)/(2*self.n)
        term=fsum(auxiliary)/self.n
        result=data+self.dose*term+RIDGE*float(np.dot(flat,flat))/2
        return result,(grad/self.n).ravel()+RIDGE*flat,data,term


def solve(obj,*,cap=CAP,gap=GAP):
    class Ceiling(Exception):
        pass

    start=np.zeros(obj.d*obj.d,np.float64)
    observations=[]
    best=None
    stopped='scipy_return'

    def evaluate(w):
        nonlocal best,stopped
        if len(observations)==cap:
            stopped='exact_evaluation_cap'
            raise Ceiling
        value,grad,_,_=obj.fast(w)
        if not np.isfinite(value) or not np.isfinite(grad).all():
            raise ValueError('e460 nonfinite solver input')
        observations.append(value)
        if best is None or value<best[0]:
            best=(value,w.copy())
        if np.dot(grad,grad)/(2*RIDGE)<=gap:
            stopped='gradient_gap'
            raise Ceiling
        return value,grad

    try:
        result=minimize(evaluate,start,jac=True,method='L-BFGS-B',options={'maxfun':cap,'maxiter':cap,'maxls':20,
                        'maxcor':10,'gtol':0.,'ftol':0.})
        stopped=f'scipy_status_{int(result.status)}'
    except Ceiling:
        pass
    exact,grad,data,aux=obj.independent(best[1])
    fast,g0,_,_=obj.fast(best[1])
    gap_value=float(np.dot(grad,grad)/(2*RIDGE))
    replay_error=float(np.max(np.abs(g0-grad)))
    passed=(gap_value<=gap and exact<=observations[0]+1e-11 and abs(fast-exact)<1e-10 and replay_error<1e-10
            and 0<len(observations)<=cap and np.isfinite(grad).all())
    return best[1].reshape(obj.d,obj.d),{'fit_only':True,'arm':obj.arm,'auxiliary_dose':obj.dose,'ridge':RIDGE,
            'objective_initial':observations[0],'objective_final':exact,'ordinary_term_final':data,'auxiliary_term_final':aux,
            'gap_bound_nats':gap_value,'independent_gradient_max_discrepancy':replay_error,
            'budget_evaluations':len(observations),'exact_evaluation_cap':cap,'independent_certificate_evaluations':1,
            'same_implementation_certificate_replay_evaluations':1,'termination':stopped,'certificate_passed':bool(passed)}
