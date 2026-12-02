"""Independent exact positive-mass, derivative, and high-precision minimizer checks."""
from decimal import Decimal as D, localcontext
from fractions import Fraction as Q
from itertools import product
import json


def mean(x):
    return sum(x)/len(x)


def allocate(a,b,s,mode):
    p,q,r=len(a),len(b),len(s)
    native_a,native_b=Q(r,p+r),Q(r,q+r)
    if mode=='balanced':
        ga=gb=(native_a+native_b)/2
    elif mode=='swap':
        ga,gb=native_b,native_a
    elif mode=='native':
        ga,gb=native_a,native_b
    else:
        raise ValueError('fixed scope')
    w_a=[(1-ga)/p]*p+[Q(0)]*q+([ga/r]*r if r else [])
    w_b=[Q(0)]*p+[(1-gb)/q]*q+([gb/r]*r if r else [])
    assert sum(w_a)==sum(w_b)==1
    assert sum(w_a[p+q:])+sum(w_b[p+q:])==native_a+native_b
    assert all(w_a[i]>0 for i in [*range(p),*range(p+q,p+q+r)])
    assert all(w_b[i]>0 for i in range(p,p+q+r))
    return tuple(w_a),tuple(w_b)


def weighted(values,weights):
    return sum(x*y for x,y in zip(values,weights,strict=True))


def derivative_at_zero(a,b,s,mode):
    k=a+b+s
    weights=allocate(a,b,s,mode)
    # Direct zero-softmax gradient on both endpoints, rather than a pre-canceled formula.
    m=len(k)
    plus=sum(t*(Q(1,m)-w) for t,w in zip(k,weights[0],strict=True))
    minus=sum(-t*(Q(1,m)-w) for t,w in zip(k,weights[1],strict=True))
    return (plus+minus)/2


def decimal(q):
    return D(q.numerator)/D(q.denominator)


def stationary(a,b,s,mode,ridge):
    k=a+b+s
    w_a,w_b=allocate(a,b,s,mode)
    both=(weighted(k,w_a),weighted(k,w_b))
    with localcontext() as ctx:
        ctx.prec=75
        k=tuple(map(decimal,k))
        ma,mb=map(decimal,both)
        ridge=decimal(ridge)
        def terms(w):
            pos=[w*x for x in k]
            neg=[-w*x for x in k]
            hp,hn=max(pos),max(neg)
            zp=[(a-hp).exp() for a in pos]
            zn=[(a-hn).exp() for a in neg]
            lp=hp+sum(zp).ln()
            ln=hn+sum(zn).ln()
            grad=(sum(x*y for x,y in zip(k,zp,strict=True))/sum(zp)-ma-
                  sum(x*y for x,y in zip(k,zn,strict=True))/sum(zn)+mb)/2+ridge*w
            value=(lp-w*ma+ln+w*mb)/2+ridge*w*w/2
            return grad,value
        lo,hi=D(-1),D(1)
        while terms(lo)[0]>=0:
            lo*=2
        while terms(hi)[0]<=0:
            hi*=2
        for _ in range(190):
            at=(lo+hi)/2
            at_grad=terms(at)[0]
            if at_grad<0:
                lo=at
            else:
                hi=at
        opt=(lo+hi)/2
        grad,loss=terms(opt)
        assert abs(grad)<D('1e-50')
        assert loss<terms(opt-D('1e-12'))[1] and loss<terms(opt+D('1e-12'))[1]
        slope=derivative_at_zero(a,b,s,mode)
        expected=1 if slope<0 else (-1 if slope>0 else 0)
        assert (1 if opt>D('1e-50') else (-1 if opt<-D('1e-50') else 0))==expected
        return str(+opt)


def main():
    e464=((Q(2),Q(1)),(Q(0),Q(-1),Q(-2)),(Q(-33),))
    checked={mode:derivative_at_zero(*e464,mode) for mode in ('native','balanced','swap')}
    assert checked=={'native':Q(1,2),'balanced':Q(-85,96),'swap':Q(-109,48)}
    outcomes={'cases':0,'native_nonnegative':0,'swapped_nonnegative':0,'balanced_nonnegative':0}
    for p,q,r,outlier in product(range(1,6),range(1,6),range(5),(-513,-33,-3,0,3,33,513)):
        a=tuple(Q(7+i,4) for i in range(p))
        b=tuple(Q(-2*j-1,3) for j in range(q))
        s=tuple(Q(outlier)+Q(j,11) for j in range(r))
        ga,gb=Q(r,p+r),Q(r,q+r)
        gamma=(ga+gb)/2
        z={mode:derivative_at_zero(a,b,s,mode) for mode in checked}
        assert z['balanced']==(1-gamma)*(mean(b)-mean(a))/2<0
        assert z['balanced']==(z['native']+z['swap'])/2
        if r:
            common=mean(s)
            assert z['native']==((gb-ga)*common+(1-gb)*mean(b)-(1-ga)*mean(a))/2
        outcomes['cases']+=1
        for method,field in (('native','native_nonnegative'),('swap','swapped_nonnegative'),('balanced','balanced_nonnegative')):
            outcomes[field]+=z[method]>=0
    instances=(e464,((Q(3),),(Q(-2),Q(-4)),(Q(75),Q(76))),
               ((Q(1),Q(2),Q(3)),(Q(0),),()),((Q(7),),(Q(-1),),(Q(-500),Q(500))))
    roots=[]
    for index,a in enumerate(instances):
        for ridge,mode in product((Q(1,10),Q(1),Q(5)),checked):
            opt=stationary(*a,mode,ridge)
            if index==0:
                roots.append({'ridge':str(ridge),'weighting':mode,'decimal_weight':opt})
    report={'generated_only':True,'passing_rational_mass_and_slope_tests':outcomes,'decimal_roots_checked':36,
            'e464_derivative_exact':{k:str(v) for k,v in checked.items()},'e464_shared_weights_native':['1/3','1/4'],
            'e464_shared_weights_balanced':['7/24','7/24'],'e464_total_shared_weight':'7/12',
            'e464_decimal_closed_roots':roots,'passed':True}
    print(json.dumps(report,sort_keys=True,separators=(',',':')))


if __name__=='__main__':
    main()
