"""Independent derivative, probability-target, and endpoint checks for the fixed design."""
import csv,math,sys
from pathlib import Path
from decimal import Decimal as D, localcontext
from collections import defaultdict
from random import Random
import numpy as np
import learn as sim

def read(name):
    with (Path(sys.argv[1])/(name+'.csv')).open() as f:
        return list(csv.DictReader(f))

def dist(r):
    q=D(r['q'])
    if r['family']=='fixed':
        v={'calibrated':q,'unanimous_A':D(1),'unanimous_B':D(0),'boundary':D(1),'below_floor':D(1)}[r['law']]
        return [(D(1),q,v)]
    rho=D(r['rho'])
    return [(q if v else 1-q,q+rho*(v-q),v) for v in (D(0),D(1))]

def cond(r):
    d=dist(r)
    if r['family']=='visible':
        _,y,v=d[int(r['branch'])]
        return [(D(1),y,v)]
    return d

def derivative(d,p,u):
    dot=sum(w*y for w,y,v in d)
    ret=u*(p-dot)/(p*(1-p))
    for w,y,v in d:
        a=D('.15')
        r=(1-a)*p+a*v
        ret+=(1-u)*(1-a)*w*((1-y)/(1-r)-y/r)
    return ret

def bisect(d,u):
    lo=D(0)
    hi=D(1)
    for _ in range(150):
        x=(lo+hi)/2
        if derivative(d,x,u)>0:
            hi=x
        else:
            lo=x
    return (lo+hi)/2

def entropy(y,p):
    return -float(y)*math.log(float(p))-(1.-float(y))*math.log1p(-float(p))

def analytic():
    rows=read('targets')
    assert len(rows)==41
    diff=slope=0.
    for r in rows:
        d=cond(r)
        f=sum(w*y for w,y,v in d)
        assert sum(w for w,y,v in d)==1 and abs(f-D(r['freq']))<D('1e-14')
        assert abs(entropy(f,f)-float(r['freq_H']))<1e-14
        assert abs(sum(float(w)*entropy(y,y) for w,y,v in d)-float(r['cond_H']))<1e-14
        for u,name in [(D(0),'mixed_target'),(D('.5'),'partial_target')]:
            x=bisect(d,u)
            diff=max(diff,float(abs(D(r[name])-x)))
            if r['law']=='unanimous_A' and not u:
                assert abs(x-D(8)/17)<D('1e-38')
        if r['family']=='hidden':
            a=D('.15')
            t=D(r['rho'])
            h=(1-a)*f
            k=h+a
            assert sum(w*v for w,y,v in d)==f
            assert all((1-t)*f+t*v==y for _,y,v in d)
            closed=(1-a)*(a-t)*f*(1-f)*(1/(k*(1-k))-1/(h*(1-h)))
            assert abs(derivative(d,f,D(0))-closed)<D('1e-48')
            slope=max(slope,float(abs(D(r['slope_at_freq'])-closed)))
    print('independent 60-digit derivative roots',len(rows)*2,'max discrepancy',diff)
    print('closed shared slope identity max discrepancy',slope)
    assert diff<1e-11 and slope<1e-12
    return rows

def derivative_check(rows):
    eps=2e-5
    def per_loss(d,z,b):
        p=1/(1+math.exp(-z))
        return sum(float(w)*entropy(y,(1-b)*p+b*float(v)) for w,y,v in d)
    maximum=0.
    combos=0
    for z in [-2.7,-.88,.04,1.18,2.5]:
        p=sim.sigmoid(np.full((5,41,1),z))
        g,w=sim.batch(p)
        for j,r in enumerate(rows):
            d=cond(r)
            for arm,u in enumerate([1.,0.,.5]):
                def loss(t):
                    return u*per_loss(d,t,0)+(1-u)*per_loss(d,t,.15)
                delta=(loss(z+eps)-loss(z-eps))/(2*eps)
                maximum=max(maximum,abs(delta-g[arm,j,0]))
                combos+=1
            assert abs(g[3,j,0]-g[0,j,0])<4e-15
            assert abs(g[4,j,0]-g[0,j,0]*w[1,j,0])<4e-15
    print('central finite differences',combos,'max discrepancy',maximum)
    assert maximum<1e-8

def scalar(rows):
    # Check an independent trajectory using the derivative of r with respect to z.
    # The simulator trains by token-dependent weighting instead.
    starts=[0.]+np.random.default_rng(840019).uniform(-1.25,1.25,16).tolist()
    check=defaultdict(list)
    times=set([0,1,2,4,8,16,32,64,128,216,512,1024,2048,4096,8192])
    for r in rows:
        d=[tuple(float(k) for k in t) for t in cond(r)]
        q=sum(w*y for w,y,v in d)
        def grad(p):
            return .85*p*(1-p)*sum(w*((1-y)/(1-t)-y/t) for w,y,v in d for t in [.85*p+.15*v])
        def avg(p):
            return .85*sum(w*(p*y/t+(1-p)*(1-y)/(1-t)) for w,y,v in d for t in [.85*p+.15*v])
        for start in starts:
            zo=zm=zh=zr=start
            for step in range(8193):
                o=1/(1+math.exp(-zo))
                m=1/(1+math.exp(-zm))
                h=1/(1+math.exp(-zh))
                s=1/(1+math.exp(-zr))
                if step in times:
                    for name,t in [('ordinary',o),('mixed',m),('partial',h),('rate',s),('restore',o)]:
                        key=(r['family'],r['law'],step,name)
                        scores=[t,entropy(q,t),sum(w*entropy(y,.85*t+.15*v) for w,y,v in d)]
                        check[key].append([float(r['mass'])*u/len(starts) for u in scores])
                zo-=.8*(o-q)
                zm-=.8*grad(m)
                zh-=.4*(grad(h)+h-q)
                zr-=.8*avg(m)*(s-q)
    maximum=[0.,0.,0.]
    for r in read('fixed')+read('visible')+read('hidden'):
        key=(r['family'],r['law'],int(r['step']),r['arm'])
        for i,(k,c) in enumerate(zip(['p','bare_nll','mixed_nll'],zip(*check.pop(key)))):
            maximum[i]=max(maximum[i],abs(math.fsum(c)-float(r[k])))
    print('scalar trajectory replay, 2,175 aggregate rows, max absolute errors in p, bare and mixed loss',maximum)
    assert not check and max(maximum)<1e-11
    checks=read('checks')
    assert len(checks)==15 and max(float(x['rate_mismatch']) for x in checks)==0.
    assert max(float(x['mixed_gradient_max']) for x in checks)<1e-13
    print('Matched cumulative weights and derivative decompositions at every recorded step')
if __name__=='__main__':
    if not __debug__:
        raise RuntimeError('Assertions must be enabled')
    with localcontext() as c:
        c.prec=60
        rows=analytic()
    derivative_check(rows)
    scalar(rows)
