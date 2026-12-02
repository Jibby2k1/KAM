"""Exact independent finite checks for the optimization lower bounds."""
from fractions import Fraction as Q
from itertools import product
import json
from pathlib import Path


def check():
    strong = perturbations = sharp = parameter = simplex = 0
    for mu, a, b, x in product((Q(1,8),Q(1,4),Q(1),Q(2)), (Q(0),Q(1,2),Q(2)),
                             (Q(-1),Q(0),Q(3,2)), (Q(i,2) for i in range(-4,5))):
        def f(t):
            return (mu+a)*t*t/2+b*t
        g=(mu+a)*x+b
        optimum=-b/(mu+a)
        err=f(x)-f(optimum)
        assert 0<=err<=g*g/(2*mu)
        assert abs(x-optimum)<=abs(g)/mu
        parameter+=1
        if a==0:
            assert err==g*g/(2*mu)
            sharp+=1
        for y in (Q(-2),Q(1,10),Q(3)):
            assert f(y)>=f(x)+g*(y-x)+mu*(y-x)**2/2
            strong+=1
        for delta in (Q(-1,64),Q(0),Q(1,64)):
            observed=g+delta
            assert err<=(abs(observed)+abs(delta))**2/(2*mu)
            perturbations+=1
    for counts in product(range(4),repeat=3):
        k=sum(counts)
        if k==0:
            continue
        p=tuple(Q(i,k) for i in counts)
        for z in product(map(Q,(-2,-1,0,1,2)),repeat=3):
            m=sum(w*t for w,t in zip(p,z))
            expected=sum(w*t*t for w,t in zip(p,z))-m*m
            residual=sum(w*(t-m)**2 for w,t in zip(p,z))
            assert expected==residual>=0
            simplex+=1
    return {"quadratic_support_pairs":strong,"gradient_perturbations":perturbations,
            "stationary_distance_checks":parameter,"sharp_objective_cases":sharp,
            "exact_simplex_curvature_witnesses":simplex,"uses_model_or_outcomes":False}


if __name__ == "__main__":
    result=check()
    here=Path(__file__).resolve().parent
    output=here/"rational-fixture.json"
    if output.exists():
        assert json.loads(output.read_bytes())==result
    print(json.dumps(result,sort_keys=True,indent=2))
