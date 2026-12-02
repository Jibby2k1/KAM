"""Finite generated exact-arithmetic comparison against coordinate formulas."""
from fractions import Fraction as Q
from itertools import product
import json


def dot(a, b):
    return sum((x*y for x,y in zip(a,b,strict=True)), Q(0))


def norm2(a):
    return dot(a,a)


def mul(x, a):
    return tuple(x*y for y in a)


def add(a,b):
    return tuple(x+y for x,y in zip(a,b,strict=True))


def project(z, w):
    radial = mul(dot(z,w)/norm2(z),z)
    return add(w,mul(-1,radial)),radial


def norm_case(z, direction, eta):
    initial = norm2(z)
    reached = norm2(add(z,mul(-eta,direction)))
    radial = dot(z,direction)
    assert reached - initial == eta*(eta*norm2(direction)-2*radial)
    criterion = eta*norm2(direction) - 2*radial
    assert (reached < initial) == (criterion < 0)
    assert (reached == initial) == (criterion == 0)
    assert (reached > initial) == (criterion > 0)
    return ("shrink" if reached < initial else "expand" if reached > initial else "equal")


def cases():
    blocks = [(Q(0),Q(0)),(Q(1),Q(0)),(Q(0),Q(-1)),(Q(2),Q(1)),
              (Q(-2),Q(1)),(Q(2,3),Q(1,2)),(Q(1,2),Q(-2,3))]
    counts = {"vectors":0,"equal_contraction_nonzero_cross_pure_radial":0,
              "zero_radial_nonzero_cross_pure_tangent":0,"both_nonzero":0,
              "zero_cross":0,"raw_update_shrink":0,"raw_update_expand":0,
              "raw_update_equal":0,"mixed_step_positive_reparameterization":0}
    for z0,z1,v0,v1 in product(blocks,repeat=4):
        z,v = z0+z1,v0+v1
        r2 = norm2(z)
        if r2==0:
            continue
        counts["vectors"] += 1
        p,q = dot(v0,z0),dot(v1,z1)
        a,b = norm2(z0),norm2(z1)
        # Scale the off-diagonal by r^3 to avoid irrational square roots.
        # This makes the exact squared-energy formulas use r^2.
        cross = mul(-q,z0)+mul(-p,z1)
        tangent, radial = project(z,cross)
        assert dot(z,cross)==-(a*q+b*p) and dot(z,tangent)==0
        assert cross==add(tangent,radial) and dot(radial,tangent)==0
        assert norm2(cross)==norm2(tangent)+norm2(radial)
        assert norm2(tangent)==a*b*(p-q)**2/r2
        assert norm2(radial)==(a*q+b*p)**2/r2
        if p==q:
            assert not any(tangent)
            if any(cross):
                counts["equal_contraction_nonzero_cross_pure_radial"] += 1
        if dot(z,cross)==0:
            assert not any(radial)
            if any(cross):
                counts["zero_radial_nonzero_cross_pure_tangent"] += 1
        if any(radial) and any(tangent):
            counts["both_nonzero"] += 1
        if not any(cross):
            counts["zero_cross"] += 1
        # r · Dnorm(z)[c] = project(c) in exact rational coordinates.
        stock, _ = project(z,v)
        assert dot(z,stock)==0
        for strength in (Q(-1),Q(0),Q(1,2)):
            restoring_multiplier = Q(11,7)
            raw = mul(restoring_multiplier,add(stock,mul(strength,cross)))
            protected = mul(restoring_multiplier,add(stock,mul(strength,tangent)))
            raw_tangent, _ = project(z,raw)
            assert dot(z,raw)==restoring_multiplier*strength*dot(z,cross)
            assert dot(z,protected)==0 and raw_tangent==protected
            eta = Q(1,16)
            counts['raw_update_'+norm_case(z,raw,eta)] += 1
            assert norm2(add(z,mul(-eta,protected)))-r2==eta**2*norm2(protected)
            radial_coefficient=dot(z,raw)/r2
            scale=1-eta*radial_coefficient
            if scale>0:
                counts["mixed_step_positive_reparameterization"] += 1
                assert add(z,mul(-eta,raw))==mul(scale,add(z,mul(-eta/scale,protected)))
    return counts


def metric_cases():
    z,v = (Q(1),Q(1)),(Q(1),Q(-1))
    j = (Q(1),Q(2))
    gram = tuple(j_i*j_i*w for j_i,w in zip(j,v,strict=True))
    assert dot(z,v)==0 and dot(z,gram)==-3
    assert any(project(z,tuple(j_i*j_i*w for j_i,w in zip(j,z,strict=True)))[0])
    z,v = (Q(2),Q(1)),(Q(1),Q(-2))
    assert dot(z,v)==0
    epsilons = (Q(1,100_000_000),Q(1,1000),Q(1,2),Q(1),Q(10))
    for eps in epsilons:
        adam = tuple(x/(abs(x)+eps) for x in v)
        assert 0 < dot(z,adam) == 2/((1+eps)*(2+eps))
    return {"gram_radial_pairing":"-3","first_adam_epsilon_one_radial_pairing":"1/3",
            "positive_first_adam_epsilon_fixture_count":len(epsilons)}


if __name__=="__main__":
    print(json.dumps({"rational_block_and_step_cases":cases(),
                      "rational_mapped_update_cases":metric_cases(),
                      "no_data_model_tensors_or_optimizer_training":True},sort_keys=True,indent=2))
