"""Independent exact rational squared and high-precision logistic replay."""

from decimal import Decimal, localcontext
from fractions import Fraction as Q
from itertools import product
import json
from random import Random


def gauge(u, v, left, right):
    return [x*s for x,s in zip(u,left,strict=True)], [y*t for y,t in zip(v,right,strict=True)]


def squared_objective(u,v,w,y,ridge):
    return (sum(w[i][j]*(x*t-y[i][j])**2 for i,x in enumerate(u) for j,t in enumerate(v)) +
            ridge*(sum(x*x for x in u)+sum(t*t for t in v)))/2


def squared_scan(u,v,w,y,ridge):
    errors=[[w[i][j]*(x*t-y[i][j]) for j,t in enumerate(v)] for i,x in enumerate(u)]
    left=[ridge*x+sum(errors[i][j]*t for j,t in enumerate(v)) for i,x in enumerate(u)]
    right=[ridge*t+sum(errors[i][j]*x for i,x in enumerate(u)) for j,t in enumerate(v)]
    return left,right


def step(u,v,w,y,ridge,eta):
    g,h=squared_scan(u,v,w,y,ridge)
    return gauge([x-eta*d for x,d in zip(u,g,strict=True)],[t-eta*d for t,d in zip(v,h,strict=True)],
                 [1]*len(u),[1]*len(v))


def curvatures(u,v,w,ridge):
    return [ridge+sum(w[i][j]*t*t for j,t in enumerate(v)) for i,_ in enumerate(u)] + [
            ridge+sum(w[i][j]*x*x for i,x in enumerate(u)) for j,_ in enumerate(v)]


def check_exact():
    rng=Random(526013)
    for _ in range(1024):
        n,m=rng.randrange(1,6),rng.randrange(1,6)
        w=[[Q(rng.randrange(5),13) for _ in range(m)] for _ in range(n)]
        y=[[Q(rng.randrange(5),11) for _ in range(m)] for _ in range(n)]
        u=[Q(rng.randrange(1,18),7) for _ in range(n)]
        v=[Q(rng.randrange(1,18),11) for _ in range(m)]
        ridge=Q(rng.randrange(1,9),17)
        Cs=curvatures(u,v,w,ridge)
        eta=Q(3,4)/(1+max(Cs))
        left,right=squared_scan(u,v,w,y,ridge)
        eps=Q(2,37)
        for side,partial in enumerate((left,right)):
            for axis,deriv in enumerate(partial):
                plus=[u.copy(),v.copy()]
                minus=[u.copy(),v.copy()]
                plus[side][axis]+=eps
                minus[side][axis]-=eps
                assert (squared_objective(*plus,w,y,ridge)-squared_objective(*minus,w,y,ridge))/(2*eps)==deriv
        after=step(u,v,w,y,ridge,eta)
        assert all(x>0 for tape in after for x in tape) and all(0<=eta*c<1 for c in Cs)
        a,b=[rng.choice([-1,1]) for _ in range(n)],[rng.choice([-1,1]) for _ in range(m)]
        g,h=gauge(u,v,a,b)
        yg=[[a[i]*b[j]*z for j,z in enumerate(ys)] for i,ys in enumerate(y)]
        assert squared_objective(u,v,w,y,ridge)==squared_objective(g,h,w,yg,ridge)
        assert step(g,h,w,yg,ridge,eta)==gauge(*after,a,b)
    assert step([Q(1)],[Q(2)],[[Q(1)]],[[Q(1)]],Q(0),Q(1))==([Q(-1)],[Q(1)])
    assert step([Q(0)],[Q(0)],[[Q(1)]],[[Q(1)]],Q(1),Q(1))==([Q(0)],[Q(0)])

    # E524 objective units, separate generated chart and plain step, no inherited optimizer outputs.
    m=n=16
    y=[[Q(1)]*m for _ in range(n)]
    w=[[Q(1,32) if j in (i,(i+1)%m) else Q(0) for j in range(m)] for i in range(n)]
    ridge=Q(1,2048)
    u=[Q(i+3,13) for i in range(n)]
    v=[Q(i+2,11) for i in range(m)]
    cap=Q(2)
    eta=Q(1,25)
    assert max(*u,*v)<=cap and max(curvatures(u,v,w,ridge))<=ridge+cap**2/16
    assert eta*(ridge+cap**2/16)<1
    assert all(x>0 for tape in step(u,v,w,y,ridge,eta) for x in tape)
    return {'rational_squared_rosters':1024,'outside_bound_step':[-1,1],
            'conditional_E524_degree_two_scaled_step_product_upper':str(eta*(ridge+cap**2/16))}


def check_logistic():
    rng=Random(526039)
    with localcontext() as context:
        context.prec=85
        d=Decimal
        e=d('1e-28')
        for _ in range(256):
            t=d(rng.randrange(-72,73))/d(11)
            phi=lambda x:(1+(-x).exp()).ln()
            answer=-d(1)/(1+t.exp())
            assert abs((phi(t+e)-phi(t-e))/(2*e)-answer)<d('1e-48')
        for _ in range(128):
            n,m=rng.randrange(1,5),rng.randrange(1,5)
            u=[d(rng.randrange(1,19))/d(7) for _ in range(n)]
            v=[d(rng.randrange(1,19))/d(9) for _ in range(m)]
            w=[[d(rng.randrange(5))/d(7) for _ in range(m)] for _ in range(n)]
            ridge=d(rng.randrange(1,7))/d(64)
            eta=(d(1)-d('1e-10'))/ridge
            loss=lambda x,y:sum(w[i][j]*phi(p*q) for i,p in enumerate(x) for j,q in enumerate(y)) + (
                 ridge/2)*(sum(z*z for z in x)+sum(z*z for z in y))
            for side,old in enumerate((u,v)):
                for axis,z in enumerate(old):
                    plus=[u.copy(),v.copy()]
                    minus=[u.copy(),v.copy()]
                    plus[side][axis]+=e
                    minus[side][axis]-=e
                    score=(loss(*plus)-loss(*minus))/(2*e)
                    data=sum(w[i][j]*(v[j] if side==0 else u[i])/(1+(u[i]*v[j]).exp())
                             for i in range(n) for j in range(m) if (i,j)[side]==axis)
                    gradient=ridge*z-data
                    assert abs(score-gradient)<d('1e-47')
                    assert z-eta*gradient>0
    return {'decimal_scalar_derivatives':256,'decimal_logistic_step_rosters':128,'precision_digits':85}


def check_sign_path():
    n=4
    complete={(i,i) for i in range(n)}|{(i,(i+1)%n) for i in range(n)}
    disconnected={(i,i) for i in range(n)}|{(i,i^1) for i in range(n)}
    teacher=(1,-1,-1,1,-1,1,1,-1)
    passed=[0,0]
    across=[]
    for anonymous in product((-1,1),repeat=2*n):
        # Compare sign-only observations. Integrate arbitrary positive observed magnitudes.
        fits=lambda graph: all(anonymous[i]*anonymous[n+j]==teacher[i]*teacher[n+j] for i,j in graph)
        if fits(complete):
            passed[0]+=1
            assert all(anonymous[i]*anonymous[n+j]==teacher[i]*teacher[n+j] for i in range(n) for j in range(n))
        if fits(disconnected):
            passed[1]+=1
            across.append(anonymous[0]*anonymous[n+2])
    assert passed==[2,4] and sorted(across)==[-1,-1,1,1]
    return {'exhaustive_signed_candidate_maps':2**(2*n),'fit_connected':passed[0],
            'fit_disconnected':passed[1],'disconnected_cross_signs':sorted(set(across))}


if __name__=='__main__':
    print(json.dumps({'study':'kam-e526-positive-rank-one-v1','generated_only':True,
                      'squared':check_exact(),'logistic':check_logistic(),'sign_path':check_sign_path()},
                     sort_keys=True,separators=(',',':')))
