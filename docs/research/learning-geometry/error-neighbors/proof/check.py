"""Independent arithmetic illustration, no training data."""
from math import exp, log, fsum
from random import Random

def check(p, inside, y, d):
    q=fsum(p[i] for i in inside)
    new=[a*(exp(d) if i in inside else 1.) for i,a in enumerate(p)]
    new=[a/fsum(new) for a in new]
    top=fsum(new[i] for i in inside)
    for i in range(len(p)):
        assert abs(new[i]/(top if i in inside else 1-top)-p[i]/(q if i in inside else 1-q))<1e-10
    full=log(new[y]/p[y])
    binary=(y in inside)*d-log(1-q+q*exp(d))
    moment=((y in inside)-q)*d
    kl=q*log(q/top)+(1-q)*log((1-q)/(1-top))
    assert abs(full-binary)<1e-10 and abs(full-moment+kl)<1e-10
    assert moment-d*d/8-1e-10<=full<=moment+1e-10
    return full

def toy(errors):
    # Eight equally confident donors. Each query sees only its matching four.
    k=[[int((i//4)==j) for i in range(8)] for j in (0,1)]
    denom=[.25+sum(row)*.25 for row in k]
    h=[max(-2,min(2,fsum(a*b for a,b in zip(row,errors))/z)) for row,z in zip(k,denom)]
    p=[.3,.2,.15,.35]
    m=fsum((.5-y)*v/2 for y,v in enumerate(h))
    g=fsum(check(p,{0,1},t,v)/2 for t,v in zip([0,2],h))
    u=fsum(exp(-(a-b)**2/2) for a in errors for b in errors)/64
    print('direction',h,'moment',round(m,6),'mean saving',round(g,6),'pair mean',round(u,6))
    return g,u

assert __debug__
e=[.5]*4+[-.5]*4
g,u=toy(e)
b,v=toy(e[::-1])
assert g>0>b and u==v
rng=Random(95730)
for _ in range(4096):
    k=rng.randrange(2,16)
    p=[.1+rng.random() for _ in range(k)]
    p=[a/fsum(p) for a in p]
    check(p,set(rng.sample(range(k),rng.randrange(1,k))),rng.randrange(k),rng.uniform(-4,4))
print("4096 variable-support numerical checks passed")
