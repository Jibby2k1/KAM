"""Exact interpolation on dyadic softmax rows, plus a toy quadratic in closed form."""
from fractions import Fraction as Q
from itertools import product
from math import exp, log1p
import json


def plus(q):return max(q,0)
def ip(p,u,v):return sum(m*a*b for m,a,b in zip(p,u,v))
def center(p,u):
    mean=sum(m*a for m,a in zip(p,u))
    return [a-mean for a in u]
def remove(p,u,v):
    d=ip(p,v,v)
    c=ip(p,u,v)/d if d else Q(0)
    return [a-c*b for a,b in zip(u,v)]
def project(p,x,u):
    return remove(p,center(p,u),center(p,x))
def feature(x,k):return [plus(t-k) for t in x]


def exact(z,y):
    # Unit conversion z = actual logit / log(2), so the softmax weights are exact.
    x=list(map(Q,z));y=list(map(Q,y))
    p=[Q(2**i,sum(2**l for l in z)) for i in z]
    slopes=[(b-a)/(w-v) for v,w,a,b in zip(x,x[1:],y,y[1:])]
    jumps=[b-a for a,b in zip(slopes,slopes[1:])]
    a=slopes[0] if slopes else Q(0)
    b=y[0]-a*x[0]
    assert [a*t+b+sum(c*plus(t-k) for c,k in zip(jumps,x[1:-1])) for t in x]==y
    features=[project(p,x,feature(x,t)) for t in x[1:-1]]
    r=project(p,x,y)
    fitted=[sum(c*f[i] for c,f in zip(jumps,features)) for i in range(len(x))]
    assert r==fitted
    energy=ip(p,r,r)
    assert ip(p,y,r)==energy
    assert sum(m*a for m,a in zip(p,r))==0 and ip(p,x,r)==0
    for j in range(1,len(x)-1):
        left=x[j]-x[j-1];right=x[j+1]-x[j]
        contrast=lambda u:(left+right)*u[j]-right*u[j-1]-left*u[j+1]
        assert contrast(y)==contrast(r)==-left*right*jumps[j-1]
        dual=[Q(0)]*len(x)
        dual[j-1],dual[j],dual[j+1]=-right/p[j-1],(left+right)/p[j],-left/p[j+1]
        assert project(p,x,dual)==dual and ip(p,y,dual)==contrast(y)
        assert all(contrast(f)==ip(p,dual,f)==0 for n,f in enumerate(features,start=1) if n!=j)
        approx=[v-jumps[j-1]*features[j-1][i] for i,v in enumerate(r)]
        assert contrast(approx)==0
        missing=[v-q for v,q in zip(r,approx)]
        assert ip(p,missing,missing)>=contrast(y)**2/ip(p,dual,dual)
        other=remove(p,r,dual)
        assert contrast(other)==0
        diff=[q-a for q,a in zip(r,other)]
        assert ip(p,diff,diff)==contrast(y)**2/ip(p,dual,dual)
    return dict(x=x,p=p,u=y,r=r,energy=energy,slopes=slopes,jumps=jumps,intercept=b)


def four():
    d=exact([0,1,2,3],[1,-1,Q(1,4),0])
    p,x,u,r=d["p"],d["x"],d["u"],d["r"]
    mu=sum(m*t for m,t in zip(p,x))
    capture={}
    for k in [mu,*x[1:-1]]:
        f=project(p,x,feature(x,k))
        capture[str(k)]=ip(p,r,f)**2/ip(p,f,f)/d['energy']
    assert mu==Q(34,15) and d['energy']==Q(13,60) and capture[str(mu)]==0
    assert d['jumps']==[Q(13,4),Q(-3,2)]
    g1,g2,gmu=(project(p,x,feature(x,k)) for k in (1,2,mu))
    assert gmu==[Q(11,15)*a for a in g2]
    assert [Q(13,4)*a-Q(45,22)*b for a,b in zip(g1,gmu)]==r
    corr=ip(p,g1,g2)**2/(ip(p,g1,g1)*ip(p,g2,g2))
    assert corr==Q(72,169)
    for j in range(-120,481):
        f=project(p,x,feature(x,Q(j,120)))
        if ip(p,f,f):
            assert ip(p,r,f)**2/ip(p,f,f)/d['energy']<=Q(97,169)
    d.update(mean=mu,single_fraction=capture,both_fraction=Q(1),
             squared_correlation=corr,mean_plus_first=[Q(-45,22),Q(13,4)],sweep_checks=601)
    return d


def spike(eps):
    x=[0.,eps,2*eps]
    masses=list(map(exp,x))
    p=[v/sum(masses) for v in masses]
    u=[0.,1.,0.]
    r=project(p,x,u)
    g=project(p,x,feature(x,eps))
    er,eg=ip(p,r,r),ip(p,g,g)
    ds=1/p[0]+4/p[1]+1/p[2]
    assert min(p)>=1/6
    assert abs(er-4/ds)<1e-13 and abs(eg/(eps*eps)-1/ds)<1e-13
    assert max(abs(v+2*w/eps) for v,w in zip(r,g))<1e-12
    assert er/4>=1/36
    # Half squared weighted error in direction r, one free coefficient, step size 1.
    # A fixed quadratic gives an exact contraction, no training required.
    t=1024
    remaining=exp(2*t*log1p(-eg))
    c=0.
    for _ in range(t):
        c+=ip(p,g,r)-eg*c
    residual=[v-c*w for v,w in zip(r,g)]
    assert abs(ip(p,residual,residual)/er-remaining)<1e-12
    return dict(epsilon=eps,coefficient=-2/eps,neutral_energy=er,curvature=eg,
                remaining_fraction=remaining,minimum_mass=min(p))


if __name__=='__main__':
    count=0;triples=0
    for levels in ([0],[0,1],[0,1,3],[0,1,2,3],[0,1,3,4,7],[0,1,2,4,5,6]):
        for utility in product((-1,0,1),repeat=len(levels)):
            exact(levels,utility)
            count+=1;triples+=max(len(levels)-2,0)
    print(json.dumps(dict(exact_rows=count,interior_triples=triples,four=four(),
                          spike=[spike(2.**(-d)) for d in range(2,15)],steps=1024,eta=1),
                     indent=2,default=str,allow_nan=False))
