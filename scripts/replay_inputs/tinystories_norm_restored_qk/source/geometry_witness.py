"""A generated two-key directional-nonlinearity witness independent of training and SDPA."""
from itertools import product
from math import exp, hypot, isclose, log
import json


def silu(x):
    return x / (1 + exp(-x))


def preserve_norm(x):
    g = tuple(map(silu,x))
    return match_norm(x,g)


def match_norm(x,g):
    old,new = hypot(*x),hypot(*g)
    return tuple(v * old / new for v in g) if new else x


def contrast(scores):
    return (scores[-1] + scores[0]) - (scores[2] + scores[1])


def read(x):
    return sum(a*b for a,b in zip(x,(0,1))) - sum(a*b for a,b in zip(x,(0,-1)))


def basis_witness():
    t=log(2.)
    q,k1,k2=(2*t,t),(2*t,0.),(0.,2*t)
    reflect=lambda u:(-u[0],u[1])
    dot=lambda a,b:sum(x*y for x,y in zip(a,b))
    assert tuple(dot(q,k) for k in (k1,k2))==tuple(dot(reflect(q),reflect(k)) for k in (k1,k2))
    rows={}
    for amount in (0.,.75,15/19,.8,1.):
        def shaped(u):
            out=match_norm(u,tuple((1-amount)*x+amount*silu(x) for x in u))
            assert isclose(hypot(*u),hypot(*out),rel_tol=1e-14)
            return out
        gap=lambda a,b,c:dot(shaped(a),shaped(b))-dot(shaped(a),shaped(c))
        regular=gap(q,k1,k2)
        reflected=gap(reflect(q),reflect(k1),reflect(k2))
        assert regular>0
        if amount==15/19:
            assert abs(reflected)<1e-14
        else:
            assert (reflected<0)==(amount>15/19)
        rows[str(amount)]={'unreflected_k1_minus_k2':regular,'reflected_k1_minus_k2':reflected}
    return {'raw_dot_reflection_exact':True,'rounded_threshold_15_over_19':15/19,
            'exact_theorem_reference':'KAM.NormMatchedSiLUBasis.norm_matched_blend_switch',
            'numeric_fixed_vectors_only':True,'score_gaps':rows}


def run():
    q=[(a+b,1.) for a,b in product((-1,1),repeat=2)]
    z=list(map(preserve_norm,q))
    pairs=list(zip(map(lambda x:hypot(*x),q),map(lambda x:hypot(*x),z)))
    linear=contrast(tuple(map(read,q)))
    shaped=contrast(tuple(map(read,z)))
    assert linear==0 and 1.9 < shaped < 2.1 and all(isclose(a,b,rel_tol=1e-14) for a,b in pairs)
    assert preserve_norm((0.,0.))==(0.,0.)
    return {'generated_only':True,'four_views':len(q),'identity_margin_factorial':linear,
            'norm_preserving_silu_query_margin_factorial':shaped,'max_absolute_norm_error':max(abs(a-b) for a,b in pairs),
            'zero_query_is_fixed':True,'no_source_or_weight_files_opened':True,
            'independent_e053_fixed_reflection_check':basis_witness()}


if __name__=='__main__':
    print(json.dumps(run(),sort_keys=True,indent=2,allow_nan=False))
