"""Independent rational box and high-precision strong-convexity/escape checks."""

from decimal import Decimal, localcontext
from fractions import Fraction as Q
from random import Random
import json


def decimal(q):
    return Decimal(q.numerator)/Decimal(q.denominator)


def exact_objective(x, edges, ridge):
    return sum(w*(x[i]*x[j]-1)**2/2 for i,j,w in edges)+sum(
        r*p*p/2 for r,p in zip(ridge,x,strict=True))


def finite_checks():
    rng=Random(549017)
    compact_checks=0
    jensen_checks=0
    curvature_checks=0
    for _ in range(1024):
        n,m=rng.randrange(1,5),rng.randrange(1,5)
        mandatory={(i,n+i%m) for i in range(n)}|{(j%n,n+j) for j in range(m)}
        extra={(i,n+j) for i in range(n) for j in range(m) if rng.randrange(3)==0}
        edges=[(i,j,Q(rng.randrange(0,9),17)) for i,j in sorted(mandatory|extra)]
        assert set(p for i,j,_ in edges for p in (i,j))==set(range(n+m))
        ridge=tuple(Q(rng.randrange(1,7),29) for _ in range(n+m))
        k=min(ridge)
        endpoints=[]
        for side in range(2):
            scale=Q(rng.randrange(2,12),5)
            x=[scale*Q(rng.randrange(5,11),5) for _ in range(n)]+[
                Q(rng.randrange(5,11),5)/(2*scale) for _ in range(m)]
            assert all(x[i]*x[j]>=Q(1,2) for i,j,_ in edges)
            if side and endpoints[0]==x:
                x[0]+=Q(1,19)
            endpoints.append(x)
        budget=max(exact_objective(x,edges,ridge) for x in endpoints)
        assert budget>0
        lower,upper,mu=k/(8*budget),2*budget/k,k*k/(4*budget)
        for x in endpoints:
            assert all(lower<=t*t<=upper for t in x)
            compact_checks+=1
            direction=[Q(rng.randrange(-4,5),3) for _ in x]
            curvature=sum(w*x[i]*x[j]*(2*x[i]*x[j]-1)*(direction[i]+direction[j])**2 for i,j,w in edges)
            curvature+=sum(2*d*d*r*t*t for d,r,t in zip(direction,ridge,x,strict=True))
            assert curvature>=mu*sum(d*d for d in direction)
            curvature_checks+=1
        with localcontext() as ctx:
            ctx.prec=86
            x,y=([decimal(t).ln() for t in q] for q in endpoints)
            t=Decimal(rng.randrange(1,31))/Decimal(31)
            z=[(1-t)*a+t*b for a,b in zip(x,y,strict=True)]
            def objective(v):
                return sum(decimal(w)*((v[i]+v[j]).exp()-1)**2/2 for i,j,w in edges)+sum(
                    decimal(r)*(2*q).exp()/2 for r,q in zip(ridge,v,strict=True))
            bonus=decimal(mu)*t*(1-t)*sum((a-b)**2 for a,b in zip(x,y,strict=True))/2
            assert objective(z)+bonus <= (1-t)*objective(x)+t*objective(y)
            jensen_checks+=1
    return {'random_incident_graphs':1024,'exact_endpoint_box_checks':compact_checks,
            'exact_curvature_lower_checks':curvature_checks,'strong_Jensen_checks_high_precision':jensen_checks}


def normalizations_and_escape():
    # E524 chart illustration close to its known attained optimum.
    lower_ridge=Q(1,2048)
    budget=Q(1,128)
    mu=lower_ridge**2/(4*budget)
    assert mu==Q(1,131072) and lower_ridge/(8*budget)==Q(1,128) and 2*budget/lower_ridge==32
    assert Q(255,32768)<budget
    certified_near_distance=Q(512,1000)
    assert certified_near_distance**2==2*Q(1,1000000)/mu
    with localcontext() as ctx:
        ctx.prec=86
        p=Q(127,128)
        balanced=decimal(p).ln()/2
        # Coherent common-factor dual rescalings keep every observed product fixed.
        for k in range(1,257):
            scale=Q(10000+k,10000)
            gauge=decimal(scale).ln()
            exact_ridge_old=32*lower_ridge*p/2
            exact_ridge_new=16*lower_ridge*p*(scale**2+1/scale**2)/2
            delta=(balanced+gauge-balanced)**2+(balanced-gauge-balanced)**2
            assert exact_ridge_new-exact_ridge_old>0
            assert exact_ridge_new-exact_ridge_old+Q(255,32768)<budget
            assert decimal(mu)*16*delta/2 <= decimal(exact_ridge_new-exact_ridge_old)

    # An isolated log-coordinate can go to minus infinity while loss stays bounded.
    for t in range(1,65):
        iso=Q(1,2**t)
        assert exact_objective((Q(1),Q(1),iso),[(0,1,Q(1))],(Q(1,8),)*3)<=Q(3,16)
        assert 2*Q(1,8)*iso**2==Q(1,2**(2*t+2))
    # A legitimate descent step can leave the half-product set without passing a higher loss.
    x,y,r=Q(2),Q(1,4),Q(1,8)
    p=x*y
    g=(p*(p-1)+r*x*x,p*(p-1)+r*y*y)
    assert g==(Q(1,4),Q(-31,128)) and sum(g)==Q(1,128)
    directional=-sum(v*v for v in g)
    assert directional==Q(-1985,16384)
    count=0
    with localcontext() as ctx:
        ctx.prec=90
        z1,z2=decimal(x).ln(),decimal(y).ln()
        for t in range(1,129):
            eta=Q(1,2**t)
            risk=lambda a,b: (((a+b).exp()-1)**2 + decimal(r)*((2*a).exp()+(2*b).exp()))/2
            after=(z1-decimal(eta*g[0]),z2-decimal(eta*g[1]))
            assert (after[0]+after[1]).exp()<decimal(Q(1,2)) and risk(*after)<risk(z1,z2)
            count+=1
    return {'E524_example_budget':str(budget),'E524_example_modulus':str(mu),
            'E524_log_distance_cap_for_gap_one_millionth':str(certified_near_distance),
            'exact_log_boundary_partial_left':str(g[0]),'exact_log_boundary_partial_right':str(g[1]),
            'exact_boundary_log_product_rate':str(-sum(g)),
            'exact_boundary_directional_loss_rate':str(directional),
            'high_precision_genuine_descent_departures':count,'isolated_unbounded_family_examples':64,
            'regular_chart_objective_gap_checks':256}


if __name__=='__main__':
    print(json.dumps({'study':'kam-log-ridge-sublevel-v1','generated_only':True,
                      'curvature':finite_checks(),'scope':normalizations_and_escape()},
                     sort_keys=True,separators=(',',':')))
