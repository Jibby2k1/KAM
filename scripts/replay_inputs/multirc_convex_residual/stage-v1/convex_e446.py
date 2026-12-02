"""Bounded full-batch ridge likelihood for an unrestricted shared bilinear residual."""
from dataclasses import dataclass
from math import fsum
from time import perf_counter

import numpy as np
from scipy.optimize import minimize


SCALE = 20.
RIDGES = (.03,.10,.30)
GAP = 2e-4
EVALUATIONS = 96
DIMS = 384


@dataclass(frozen=True)
class Slab:
    lower: int
    upper: int
    offsets: np.ndarray
    rows: np.ndarray
    keys: np.ndarray


class Ragged:
    def __init__(self, corpus, anchor, chunk=128):
        offsets=corpus.offsets
        n=len(corpus.qref)
        if anchor.dtype!=np.float64 or anchor.shape!=corpus.kref.shape or not np.isfinite(anchor).all():
            raise ValueError('e446-exact-frozen-score-anchor')
        if not 0 < len(anchor) <= 128_000:
            raise ValueError('e446-bounded-candidate-occurrence-cap')
        self.query=np.ascontiguousarray(corpus.query_vectors[corpus.qref],dtype=np.float64)
        self.offsets=offsets
        self.anchor=anchor
        self.d=self.query.shape[1]
        slabs=[]
        for a in range(0,n,chunk):
            b=min(a+chunk,n)
            lo,hi=offsets[a],offsets[b]
            store=np.ascontiguousarray(corpus.key_vectors[corpus.kref[lo:hi]],dtype=np.float64)
            slabs.append(Slab(a,b,offsets[a:b+1]-lo,np.repeat(np.arange(b-a),np.diff(offsets[a:b+1])),store))
        self.slabs=tuple(slabs)

    def forward(self,matrix):
        if matrix.shape!=(self.d,self.d) or matrix.dtype!=np.float64 or not np.isfinite(matrix).all():
            raise ValueError('e446-full-bilinear-fp64-state')
        projected=self.query@matrix
        for slab in self.slabs:
            a,b=slab.lower,slab.upper
            lo,hi=self.offsets[a],self.offsets[b]
            value=self.anchor[lo:hi]+SCALE*np.einsum('ij,ij->i',slab.keys,projected[a:b][slab.rows])
            yield slab,lo,hi,value

    def logits(self,matrix):
        return np.concatenate([values for _,_,_,values in self.forward(matrix)])

    def mass(self,supports):
        targets=np.zeros(len(self.anchor),dtype=np.float64)
        for a,b,chosen in zip(self.offsets[:-1],self.offsets[1:],supports,strict=True):
            if not chosen or tuple(sorted(set(chosen)))!=chosen or any(not 0<=j<b-a for j in chosen):
                raise ValueError('e446-full-list-multi-positive-support')
            targets[a+np.asarray(chosen)]=1./len(chosen)
        return targets

    def objective(self, flat, targets, ridge):
        n=len(self.query)
        matrix=flat.reshape(self.d,self.d)
        weighted=np.empty_like(self.query)
        losses=[]
        for block,lo,hi,values in self.forward(matrix):
            starts=block.offsets[:-1]
            maxima=np.maximum.reduceat(values,starts)
            z=values-maxima[block.rows]
            exps=np.exp(z)
            partition=np.add.reduceat(exps,starts)
            gold=targets[lo:hi]
            losses.append(float(np.log(partition).sum()-np.dot(gold,z)))
            delta=exps/partition[block.rows]-gold
            weighted[block.lower:block.upper]=np.add.reduceat(block.keys*delta[:,None],starts,axis=0)
        unpenalized=fsum(losses)/n
        ridge_loss=.5*ridge*float(np.dot(flat,flat))
        gradient=(SCALE/n)*(self.query.T@weighted).ravel()+ridge*flat
        if not np.isfinite(gradient).all() or not np.isfinite(unpenalized+ridge_loss):
            raise ValueError('e446-finite-regularized-likelihood-gradient')
        return unpenalized+ridge_loss,gradient,unpenalized,ridge_loss


    def verify_objective(self, flat, supports, ridge):
        """Recompute with individual lists and explicit positive-key averages."""
        matrix=flat.reshape(self.d,self.d)
        gradient_keys=np.empty_like(self.query)
        terms=[]
        for block in self.slabs:
            for i, (a,b) in enumerate(zip(block.offsets[:-1],block.offsets[1:],strict=True)):
                row=block.lower+i
                at=self.offsets[row]
                keys=block.keys[a:b]
                score=self.anchor[at:at+b-a]+SCALE*(keys@(self.query[row]@matrix))
                shifted=score-score.max()
                exp=np.exp(shifted)
                partition=exp.sum()
                selected=np.asarray(supports[row])
                terms.append(float(np.log(partition)-shifted[selected].mean()))
                gradient_keys[row]=(exp@keys)/partition-keys[selected].mean(axis=0)
        data=fsum(terms)/len(self.query)
        penalty=.5*ridge*float(np.dot(flat,flat))
        grad=(SCALE/len(self.query))*(self.query.T@gradient_keys).ravel()+ridge*flat
        return data+penalty,grad,data,penalty


def solve(panel, supports, ridge, *, evaluations=EVALUATIONS, gap=GAP):
    if not np.isfinite(ridge) or ridge<=0 or evaluations<=0 or gap<=0:
        raise ValueError('e446-registered-positive-regularization-and-budget')
    targets=panel.mass(supports)
    zero=np.zeros(panel.d**2,dtype=np.float64)
    ledger=[]
    best=None
    started=perf_counter()

    class BudgetOrCertificate(Exception):
        def __init__(self,reason):
            self.reason=reason

    def function(flat):
        nonlocal best
        if len(ledger)==evaluations:
            raise BudgetOrCertificate('evaluation_cap')
        values=panel.objective(flat,targets,ridge)
        loss,grad,_,_=values
        gap_now=float(np.dot(grad,grad)/(2*ridge))
        ledger.append(loss)
        if best is None or loss < best[0]:
            best=(loss,flat.copy())
        if gap_now<=gap:
            raise BudgetOrCertificate('gradient_gap')
        return loss,grad

    try:
        receipt=minimize(function,zero,method='L-BFGS-B',jac=True,
                         options={'maxfun':evaluations,'maxiter':evaluations,'maxcor':10,'ftol':0.,'gtol':0.,'maxls':20})
        stop='scipy_status_'+str(int(receipt.status))
    except BudgetOrCertificate as halt:
        stop=halt.reason
    if best is None:
        raise ValueError('e446-objective-initialization-ledger')
    result=best[1].reshape(panel.d,panel.d)
    objective,grad,data,penalty=panel.verify_objective(best[1],supports,ridge)
    norm=float(np.linalg.norm(grad))
    worst=norm*norm/(2*ridge)
    valid=bool(np.isfinite(objective) and np.isfinite(grad).all() and 0<len(ledger)<=evaluations
               and abs(best[0]-objective)<=1e-11 and objective<=ledger[0]+1e-12 and worst<=gap)
    return result,{'ridge':ridge,'objective_initial':ledger[0],'objective_final':objective,'unpenalized_fit_nll':data,
                   'ridge_penalty':penalty,'gradient_norm':norm,'gap_bound_nats':worst,
                   'certificate_passed':bool(valid),'objective_gradient_evaluations':len(ledger),
                   'separate_certificate_evaluations':1,'fixed_evaluation_cap':evaluations,'stop':stop,
                   'wall_s':perf_counter()-started}


def spectrum(mat):
    s=np.linalg.svd(mat,compute_uv=False)
    tolerance=max(mat.shape)*np.finfo(np.float64).eps*s[0]
    norm=np.linalg.norm(s)
    return {'algebraic_rank_at_matrix_epsilon_tolerance':int(np.count_nonzero(s>tolerance)),
            'matrix_rank_tolerance':float(tolerance),'frobenius_norm':float(norm),
            'rank16_tail_frobenius_fraction':float(np.linalg.norm(s[16:])/norm) if norm else 0.,
            'singular_values_descending':s.tolist()}
