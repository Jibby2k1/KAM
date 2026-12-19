"""Exhaust eight atoms, then cross two independent draws. The tables contain no observations."""
from fractions import Fraction as Q
from itertools import product
from math import log,exp,fsum,isclose
from pathlib import Path
import csv,hashlib
assert __debug__
def check(x,y):
    assert isclose(x,y,abs_tol=2.e-15,rel_tol=1.e-14),(x,y)
def table(name,rows):
    with open(name,'x',newline='') as f:
        w=csv.DictWriter(f,fieldnames=rows[0])
        w.writeheader()
        w.writerows(rows)
def law(d):
    out=[]
    for a,b,y in product((-1,1),(-1,1),(0,1)):
        r=y-Q(1,2)
        p=(Q(1,2)+d*a*b*2*r)/4
        assert p>0
        out.append((p,a,b,y,r))
    assert sum(z[0] for z in out)==1
    return out
data=[];kernels=[]
for d in (Q(0),Q(1,10),Q(3,10),-Q(3,10),Q(2,5)):
    x=law(d)
    marginal=[sum(p for p,a,b,y,r in x if y==i) for i in (0,1)]
    assert marginal==[Q(1,2)]*2
    moments=[sum(p*r*f(a,b) for p,a,b,y,r in x) for f in
             (lambda a,b:1,lambda a,b:a,lambda a,b:b,lambda a,b:a*b)]
    assert moments==[0,0,0,d]
    col=sum(p*p for p,a,b,y,r in x)
    assert col==(1+4*d*d)/8
    assert sum(z*z for z in marginal)==Q(1,2)
    mutual=fsum(p*log(8*p) for p,a,b,y,r in x)
    gain=lambda sign:fsum(p*log(1+4*r*d*a*b*sign) for p,a,b,y,r in x)
    opt,wrong=gain(1),gain(-1)
    sham=fsum(p*log(1+4*r*d*j)/2 for p,a,b,y,r in x for j in (-1,1))
    check(mutual,opt)
    check(sham,(opt+wrong)/2)
    check(opt,(.5+d)*log(1+2*d)+(.5-d)*log(1-2*d))
    assert d==0 or opt>0>sham>wrong
    data.append(dict(delta=float(d),p_positive=float(marginal[1]),residual_collision=.5,
                mean=float(moments[0]),a=float(moments[1]),b=float(moments[2]),ab=float(moments[3]),
                joint_collision=float(col),product_collision=.125,renyi2_joint_vs_product=log(8*col),
                shannon_nats=mutual,correct_nats=opt,wrong_nats=wrong,sham_nats=sham))
    for s in (.5,1.,2.):
        k=lambda z:exp(-z/(2*s*s))
        pair=fsum(p*q*k((r-t)**2) for (p,a,b,y,r),(q,u,v,w,t) in product(x,x))
        zero=fsum(p*k(r*r) for p,a,b,y,r in x)
        cond=fsum(p*q*r*t*k((a-u)**2+(b-v)**2) for (p,a,b,y,r),(q,u,v,w,t) in product(x,x))
        check(pair,(1+k(1))/2)
        check(zero,k(.25))
        check(cond,d*d*(1-k(4))**2/4)
        kernels.append(dict(delta=float(d),sigma=s,unscaled_error_potential=pair,
                            correntropy_zero=zero,squared_conditional_moment=cond))
table('exact.csv',data)
table('kernels.csv',kernels)
print('Verified five 8-atom laws, 15 independent pair sums, four signed moments and three evidence interventions per law.')
