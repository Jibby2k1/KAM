"""Exact rational role witnesses and separate finite logistic controls for E684."""

from fractions import Fraction as F
from itertools import combinations, product
import json


def dot(u, v):
    return sum(a*b for a,b in zip(u,v,strict=True))


def add(u, v):
    return tuple(a+b for a,b in zip(u,v,strict=True))


def sub(u, v):
    return tuple(a-b for a,b in zip(u,v,strict=True))


def scale(a, u):
    return tuple(a*x for x in u)


def identity(n):
    return tuple(tuple(F(i == j) for j in range(n)) for i in range(n))


def outer(z):
    return tuple(tuple(a*b for b in z) for a in z)


def mat_add(A, B):
    return tuple(add(a,b) for a,b in zip(A,B,strict=True))


def mat_scale(x, A):
    return tuple(scale(x,a) for a in A)


def transpose(A):
    return tuple(zip(*A,strict=True))


def mat_mul(A, B):
    return tuple(tuple(dot(a,b) for b in transpose(B)) for a in A)


def apply(A, v):
    return tuple(dot(row,v) for row in A)


def determinant(A):
    if not A:
        return F(1)
    return sum((-1)**j*A[0][j]*determinant(tuple(row[:j]+row[j+1:] for row in A[1:]))
               for j in range(len(A)))


def psd(A):
    if transpose(A) != A:
        return False
    ids = tuple(range(len(A)))
    for n in range(1,len(ids)+1):
        for s in combinations(ids,n):
            if determinant(tuple(tuple(A[i][j] for j in s) for i in s)) < 0:
                return False
    return True


def project(z):
    size = dot(z,z)
    return mat_scale(1/size if size else F(0),outer(z))


def exact_iterable_operators():
    vals = tuple(F(n,3) for n in range(-6,7))
    return tuple(((1-t*t)/(1+t*t),2*t/(1+t*t)) for t in vals)


def witnesses():
    units = exact_iterable_operators()
    count, checked = 0, 0
    I = identity(2)
    for u,v,L in product(units,units,(F(0),F(1,3),F(1),F(3))):
        align = dot(u,v)
        low,high = L*(align-1)/2,L*(align+1)/2
        for z,value in ((sub(u,v),low),(add(u,v),high)):
            P = project(z)
            E = mat_scale(L,P)
            K = mat_add(I,E)
            H = mat_add(I,mat_scale(-L/(1+L),P))
            rho = 1/(1+L)
            assert mat_mul(P,P) == P
            assert psd(E) and psd(mat_add(mat_scale(L,I),mat_scale(-1,E)))
            assert mat_mul(H,K) == I and mat_mul(K,H) == I
            assert psd(mat_add(H,mat_scale(-rho,I))) and psd(mat_add(I,mat_scale(-1,H)))
            assert dot(u,apply(E,v)) == value
            assert dot(u,apply(K,v)) == align+value
            checked += 1
        for z in units:
            # An interior PSD contraction with unequal directions can also realize every convex
            # mixture of the endpoints. The sampled rational rank projections stay in the band.
            E = mat_scale(L,project(z))
            assert low <= dot(u,apply(E,v)) <= high
            count += 1
    zeros = ((F(0),F(0)),(F(1),F(0)))
    assert dot(zeros[0],apply(project(zeros[1]),zeros[1])) == 0
    return {"sampled_directional_enclosures":count, "sharp_endpoint_witnesses":checked,
            "exact_zero_axis_endpoint":True}


def independent_normalization():
    I = identity(2)
    S = ((F(2),F(0)),(F(0),F(3)))
    W = ((F(1,2),F(0)),(F(0),F(1,3)))
    F0 = mat_mul(S,S)
    u,v = (F(1),F(0)), (F(7,25),F(24,25))
    raw_role,raw_force = apply(S,u),apply(S,v)
    assert apply(W,raw_role) == u and apply(W,raw_force) == v
    P = project(sub(u,v))
    K = mat_add(I,P)
    G = mat_add(I,mat_scale(F(-1,2),P))
    H = mat_mul(mat_mul(S,G),S)
    assert mat_mul(mat_mul(W,H),W) == G
    assert psd(mat_add(H,mat_scale(F(-1,2),F0))) and psd(mat_add(F0,mat_scale(-1,H)))
    x = apply(W,apply(K,v))
    assert apply(H,x) == raw_force
    margin = dot(raw_role,x)
    assert margin == dot(u,apply(K,v)) == F(-2,25) < 0 < dot(u,v)
    positive = (F(3,5),F(4,5))
    lower = dot(u,positive) + (dot(u,positive)-1)/2
    assert lower == F(2,5) > 0
    boundary_u,boundary_v = (F(1),F(0),F(0)), (F(1,3),F(2,3),F(2,3))
    boundary_K = mat_add(identity(3),project(sub(boundary_u,boundary_v)))
    assert dot(boundary_u,apply(boundary_K,boundary_v)) == 0
    return {"whitened_raw_baseline":str(dot(u,v)),"whitened_fitted_reversal":str(margin),
            "independent_positivity_lower":str(lower),"equal_threshold_attained_tie":True}


def log_two():
    t = F(1,3)
    order = 36
    lo = 2*sum(t**(2*j+1)/(2*j+1) for j in range(order))
    tail = 2*t**(2*order+1)/((2*order+1)*(1-t*t))
    return lo,lo+tail


def logistic_bounds():
    lo,hi = log_two()
    # Derivative of the centered slope at ±log 2 and ±log 4, normalized by 1/4.
    endpoint_coeff = (F(8,9),F(16,25))
    exact_secants = ((F(2,3)/hi,F(2,3)/lo),(F(3,5)/hi,F(3,5)/lo))
    assert all(w <= s[0] <= s[1] <= 1 for w,s in zip(endpoint_coeff,exact_secants,strict=True))
    # A shifted origin with margin log 4 has higher curvature at the point of zero margin.
    assert endpoint_coeff[-1] < 1
    return {"endpoint_weight_ratios":[str(w) for w in endpoint_coeff],
            "strict_interior_secant_enclosures":[[str(s[0]),str(s[1])] for s in exact_secants],
            "nonzero_anchor_can_raise_hessian_above_origin":True}


def active_constraints():
    # Both constraints are active with positive multipliers for the same quadratic H=I.
    wp,wm = (F(4,5),F(3,5)),(F(3,5),F(4,5))
    lp,lm = F(2),F(1)
    dp,dm = scale(1+lp,wp),scale(1+lm,wm)
    assert dot(wp,wp) == dot(wm,wm) == 1
    normal_diff = sub(scale(lp,wp),scale(lm,wm))
    predicted = sub(dp,dm)
    actual = sub(wp,wm)
    midpoint_split = add(scale((lp+lm)/2,actual),scale((lp-lm)/2,add(wp,wm)))
    assert actual == sub(predicted,normal_diff) and normal_diff == midpoint_split
    assert predicted[1] == F(1,5) and actual[1] == F(-1,5)

    # Matched actual logistic rows ±1 with unit ridge and radius 1/4.
    # The upper bound exp(1/4) <= 4/3 follows from exp(-1/4) >= 3/4.
    r = F(1,4)
    assert r - 1/(1+F(4,3)) < 0
    # This derivative allows the exact positive-schedule optimum at +r; reflection gives -r.
    L0 = F(5,4)
    force_delta = 1
    assert 2*r < force_delta/L0
    return {"quadratic_naive_role":str(predicted[1]),"quadratic_actual_role":str(actual[1]),
            "actual_logistic_capped_gap":str(2*r),"actual_logistic_naive_interior_floor":str(force_delta/L0)}


if __name__ == "__main__":
    print(json.dumps({
        "study":"e684-logistic-secant-ranking",
        "generated_only":True,
        "sharpness":witnesses(),
        "role_and_whitening":independent_normalization(),
        "scalar_logistic":logistic_bounds(),
        "active_multiplier":active_constraints(),
    },indent=2,sort_keys=True))
