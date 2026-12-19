"""Train the exact population study. Requires NumPy, no datasets."""
from pathlib import Path
import argparse
import csv
import numpy as np
from dataclasses import dataclass

A=.15
T=(0,1,2,4,8,16,32,64,128,216,512,1024,2048,4096,8192)
ARMS=('ordinary','mixed','partial','restore','rate')
ETA=.8
np.seterr(all='raise')

@dataclass(frozen=True)
class World:
    family:str
    law:str
    q:float
    rho:object
    branch:str
    mass:float
    prob:tuple
    vote:tuple
    truth:tuple

def worlds():
    for law,q,v in [('calibrated',.55,.55),('unanimous_A',.55,1.),('unanimous_B',.55,0.),
                    ('boundary',.15,1.),('below_floor',.10,1.)]:
        yield World('fixed',law,q,None,'fixed',1.,(1.,0.),(v,v),(q,q))
    for q in [.20,.50,.55,.80]:
        for rho in [0.,.15,.30]:
            law=f'q{round(100*q):02d}_r{round(100*rho):02d}'
            t=tuple(q+rho*(v-q) for v in (0,1))
            yield World('hidden',law,q,rho,'shared',1.,(1.-q,q),(0.,1.),t)
            for k in (0,1):
                yield World('visible',law,q,rho,str(k),(1.-q,q)[k],(1.,0.),(k,k),(t[k],t[k]))

W=tuple(worlds())
B,Q0,Q1,Y0,Y1,V0,V1=[np.array(u)[:,None] for u in zip(
    *[(w.mass,*w.prob,*w.truth,*w.vote) for w in W])]
Q=Q0*Y0+Q1*Y1

def sigmoid(z):
    return 1/(1+np.exp(-z))

def nll(y,p):
    return -y*np.log(p)-(1-y)*np.log1p(-p)

def components(p):
    y=Q
    bare=nll(y,p)
    mixed=Q0*nll(Y0,(1-A)*p+A*V0)+Q1*nll(Y1,(1-A)*p+A*V1)
    return bare,mixed

def direct_grad(p):
    def one(v,y):
        r=(1-A)*p+A*v
        return (1-A)*(r-y)/(r*(1-r))
    return Q0*one(V0,Y0)+Q1*one(V1,Y1)

def solve(ordinary):
    lo=np.zeros_like(Q)
    hi=np.ones_like(Q)
    for _ in range(64):
        p=(hi+lo)/2
        slope=direct_grad(p)
        if ordinary:
            slope=ordinary*(p-Q)/(p*(1-p))+(1-ordinary)*slope
        hi=np.where(slope>0,p,hi)
        lo=np.where(slope<=0,p,lo)
    return (hi+lo)/2

def targets():
    m=solve(0)
    # The closed form is the official target whenever the bank is fixed.
    fixed=np.array([w.family!='hidden' for w in W])[:,None]
    exact=np.clip((Q-A*V0)/(1-A),0.,1.)
    assert np.max(np.abs((m-exact)[fixed]))<1e-13
    m=np.where(fixed,exact,m)
    return np.stack([Q,m,solve(.5),Q,Q])

def pair(p,restored=False):
    def one(v,y):
        r=(1-A)*p+A*v
        w0=(1-A)*p/r
        w1=(1-A)*(1-p)/(1-r)
        logit0=(p-1)*w0
        logit1=p*w1
        if restored:
            logit0=logit0/w0
            logit1=logit1/w1
        return y*logit0+(1-y)*logit1,y*w0+(1-y)*w1
    l,r=one(V0,Y0),one(V1,Y1)
    return Q0*l[0]+Q1*r[0],Q0*l[1]+Q1*r[1]

def batch(p):
    gm,wm=pair(p[1])
    gh,wh=pair(p[2])
    gr,_=pair(p[3],True)
    grad=np.stack([p[0]-Q,gm,.5*(gh+p[2]-Q),gr,wm*(p[4]-Q)])
    one=np.ones_like(wm)
    weight=np.stack([one,wm,.5*(wh+one),one,wm])
    return grad,weight

def flatten(u):
    return u.tolist()

def metrics(p,g,w,area,target):
    b,m=components(p)
    q=Q[None,:,:]
    ceiling=Q0*nll(Y0,Y0)+Q1*nll(Y1,Y1)
    fq=nll(Q,Q)
    return dict(p=p,dp=np.abs(p-q),dt=np.abs(p-target),predicted=(1-A)*p+A*(Q0*V0+Q1*V1),
                bare_nll=b,mixed_nll=m,bare_regret=b-fq,mixed_regret=m-ceiling,
                gradient=g,mean_weight=w,weight_spent=area)

def write(filename,rows):
    with filename.open('x',newline='') as f:
        out=csv.DictWriter(f,fieldnames=rows[0].keys(),lineterminator='\n')
        out.writeheader()
        out.writerows(rows)

def descriptors():
    out={}
    for i,row in enumerate(W):
        out.setdefault((row.family,row.law),[]).append(i)
    return out

def summary(step,data):
    rows=[]
    for (family,law),idx in descriptors().items():
        ctx=W[idx[0]]
        values={k:np.sum(v[:,idx]*B[idx],axis=1) for k,v in data.items()}
        assert abs(sum(W[i].mass for i in idx)-1)<1e-14
        for j,key in enumerate(ARMS):
            row=dict(family=family,law=law,q=ctx.q,rho=ctx.rho,arm=key,step=step)
            for k,v in values.items():
                row[k]=v[j].mean()
            row.update(p_min=values['p'][j].min(),p_max=values['p'][j].max(),
                       max_dt=data['dt'][j,idx].max(),max_dp=data['dp'][j,idx].max())
            rows.append(row)
    return rows

def train(path):
    if not __debug__:
        raise RuntimeError('Assertions must be enabled')
    goals=targets()
    starts=np.r_[0.,np.random.default_rng(840019).uniform(-1.25,1.25,16)]
    z=np.broadcast_to(starts,(5,len(W),len(starts))).copy()
    area=np.zeros_like(z)
    sizes=0
    tables=[]
    checks=[]
    history={}
    for step in range(T[-1]+1):
        p=sigmoid(z)
        g,w=batch(p)
        sizes=max(sizes,np.abs(p[0]-p[3]).max())
        if step in T:
            met=metrics(p,g,w,area,goals)
            tables.extend(summary(step,met))
            history[step]=(p.copy(),met['bare_nll'].copy())
            checks.append(dict(step=step,restoration_max=np.max(np.abs(p[0]-p[3])),
                        rate_mismatch=np.max(np.abs(area[1]-area[4])),
                        mixed_gradient_max=np.abs(g[1]-direct_grad(p[1])*p[1]*(1-p[1])).max()))
        if step!=T[-1]:
            z-=ETA*g
            area+=w
    p216=history[216][0]
    pfinal=history[T[-1]][0]
    laws=[0,1,2]
    gates=[]
    def test(label,result,required):
        gates.append(dict(test=label,observed=result,upper_exclusive=required,passed=bool(result<required)))
    test('all_steps_restored_error',sizes,1e-11)
    for j in [0,1,4]:
        test('target_error_216_'+ARMS[j],np.abs(p216[j,laws]-goals[j,laws]).max(),1e-5)
    test('favored_A_reversal',p216[1,1].max(),.5)
    test('opposite_B_direction',-p216[1,2].min(),-.55)
    for lower,higher in [(216,1024),(1024,8192)]:
        for i in [3,4]:
            name=f'{W[i].law}_{lower}_to_{higher}'
            test(name+'_distance',(history[higher][0][1,i]-history[lower][0][1,i]).max(),0)
            test(name+'_bare_nll',(history[lower][1][1,i]-history[higher][1][1,i]).max(),0)
    for i,item in enumerate(W):
        if item.family!='hidden':
            continue
        q=item.q
        a=pfinal[1,i]
        b=pfinal[2,i]
        test(item.law+'_optimizer_target',np.abs(pfinal[1:3,i]-goals[1:3,i]).max(),1e-8)
        sign=np.sign((A-item.rho)*(2*q-1))
        if sign:
            test(item.law+'_order',max((sign*(a-b)).max(),(sign*(b-q)).max()),0.)
        else:
            test(item.law+'_no_shift',np.abs(pfinal[1:3,i]-q).max(),1e-8)
    facts=[]
    for i,ctx in enumerate(W):
        facts.append(dict(family=ctx.family,law=ctx.law,branch=ctx.branch,q=ctx.q,rho=ctx.rho,
                          mass=ctx.mass,freq=Q[i,0],mixed_target=goals[1,i,0],partial_target=goals[2,i,0],
                          slope_at_freq=direct_grad(Q)[i,0],cond_H=(Q0*nll(Y0,Y0)+Q1*nll(Y1,Y1))[i,0],
                          freq_H=nll(Q,Q)[i,0]))
    write(path/'targets.csv',facts)
    write(path/'checks.csv',checks)
    write(path/'decisions.csv',gates)
    for family in ['fixed','hidden','visible']:
        write(path/(family+'.csv'),[r for r in tables if r['family']==family])
    print('starts',len(starts),'parameters per arm per start',len(W),'recorded rows',len(tables))
    print('checks',len(gates),'passed',sum(r['passed'] for r in gates))
    assert all(r['passed'] for r in gates),[r for r in gates if not r['passed']]

if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('destination',type=Path)
    args=parser.parse_args()
    train(args.destination)
