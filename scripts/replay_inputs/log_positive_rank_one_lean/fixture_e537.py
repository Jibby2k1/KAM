"""Generated finite-ray derivative, strict convexity, and exact optimum checks."""

from decimal import Decimal, localcontext
from fractions import Fraction as Q
from random import Random
import json


def as_decimal(v):
    return Decimal(v.numerator)/Decimal(v.denominator)


def exact_regular_and_boundary():
    n,m,degree=16,32,2
    w,ridge=Q(1,m),Q(1,2048)
    rho=m*ridge/degree
    product=1-rho
    # Each log-coordinate derivative sums exactly the degree weighted edge derivatives plus ridge.
    assert degree*w*product*(product-1)+ridge*product==0
    objective=m*w*(product-1)**2/2+2*n*(ridge/2)*product
    assert objective==rho-rho**2/2==Q(255,32768)
    assert product>=Q(1,2)
    assert 1-Q(1,2)==Q(1,2)
    assert 1-Q(3,4)<Q(1,2)
    p=Q(1,4)
    lam=Q(1,8)
    bad_pair_curvature=p*(2*p-1+lam)
    assert bad_pair_curvature==Q(-3,32)
    return {'regular_rho':str(rho),'regular_uniform_edge_product':str(product),
            'exact_regular_optimum':str(objective),'uniform_regular_log_gradient_exact_zero':True,
            'half_boundary_included':True,'nonconvex_pair_witness_second_derivative':str(bad_pair_curvature)}


def positive_path_fixture():
    rng=Random(537019)
    all_checks=0
    boundary_edges=0
    hessian_checks=0
    with localcontext() as ctx:
        ctx.prec=92
        d=Decimal
        for _ in range(1024):
            lsize,rsize=rng.randrange(1,5),rng.randrange(1,5)
            edges=[(i,lsize+j,Q(rng.randrange(0,8),13)) for i in range(lsize) for j in range(rsize)
                   if rng.randrange(0,5)>0]
            penalty=[Q(rng.randrange(1,10),19) for _ in range(lsize+rsize)]
            tapes=[]
            for role in range(2):
                base=Q(rng.randrange(2,12),7)
                origin=[base*Q(rng.randrange(4,12),4) for _ in range(lsize)] + [
                        Q(rng.randrange(4,12),4)/(2*base) for _ in range(rsize)]
                assert all(origin[i]*origin[j]>=Q(1,2) for i,j,_ in edges)
                boundary_edges+=sum(origin[i]*origin[j]==Q(1,2) for i,j,_ in edges)
                tapes.append([as_decimal(x).ln() for x in origin])
            x,y=tapes
            if x==y:
                # Distinct endpoints are required for strict Jensen.
                y[0]+=d(1)/7
            direction=[b-a for a,b in zip(x,y,strict=True)]

            def loss(t):
                z=[a+t*b for a,b in zip(x,direction,strict=True)]
                edge=sum(as_decimal(w)*((z[i]+z[j]).exp()-1)**2/2 for i,j,w in edges)
                vertex=sum(as_decimal(r)*(2*v).exp()/2 for r,v in zip(penalty,z,strict=True))
                return edge+vertex

            t=d(rng.randrange(1,20))/20
            actual=loss(t)
            proposed=(1-t)*loss(d(0))+t*loss(d(1))
            assert actual<proposed
            all_checks+=1
            if hessian_checks<256:
                state=[a+t*b for a,b in zip(x,direction,strict=True)]
                pairs=[(as_decimal(w),(state[i]+state[j]).exp(),direction[i]+direction[j]) for i,j,w in edges]
                edge_second=sum(w*p*(2*p-1)*s*s for w,p,s in pairs)
                vertex_second=sum(2*as_decimal(r)*(2*z).exp()*a*a
                                  for r,z,a in zip(penalty,state,direction,strict=True))
                expected=edge_second+vertex_second
                h=d('1e-21')
                numerical=(loss(t+h)+loss(t-h)-2*actual)/(h*h)
                assert expected>0 and abs(numerical-expected)<d('1e-34')
                hessian_checks+=1
    return {'distinct_feasible_segment_Jensen_checks':all_checks,'high_precision_ray_second_difference_checks':hessian_checks,
            'feasible_endpoint_edges_exactly_half':boundary_edges,'precision_digits':92}


if __name__=='__main__':
    print(json.dumps({'study':'kam-e537-positive-rank-one-log-convexity-v1','generated_only':True,
                      'exact_rational':exact_regular_and_boundary(),'finite_ray':positive_path_fixture()},
                     sort_keys=True,separators=(',',':')))
