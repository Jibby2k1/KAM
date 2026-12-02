"""Independent exact rational checks for norm-matched factor-gradient geometry."""

from argparse import ArgumentParser
from fractions import Fraction as Q
from hashlib import sha256
from itertools import product
import json
from math import sqrt
from pathlib import Path
import sys


def dot(left,right):
    return sum((a*b for a,b in zip(left,right,strict=True)),Q(0))


def magnitude2(v):
    return dot(v,v)


def add(left,right):
    return tuple(a+b for a,b in zip(left,right,strict=True))


def multiply(c,v):
    return tuple(c*a for a in v)


def circle(t):
    return ((1-t*t)/(1+t*t),2*t/(1+t*t),Q(0))


def exact_vector_grid():
    u=(Q(1),Q(0),Q(0))
    circle_rays=sorted(set(circle(Q(i,j)) for i in range(-10,11) for j in (1,2,3)))
    rays=circle_rays+[(-Q(1),Q(0),Q(0))]
    vectors=list(product((Q(-3),Q(-1),Q(0),Q(1),Q(3)),repeat=3))
    counts={"all_direction_maximin_bounds":0,"nondegenerate_ellipse_bounds":0,
            "strict_ellipses_with_out_of_span_motion":0,"all_in_span_ellipses_sharp":0,
            "antipodal_cannot_jointly_descend":0,"bisector_sharpness":0}
    for v in rays:
        assert magnitude2(u)==magnitude2(v)==1
        c=dot(u,v)
        det=1-c*c
        for d in vectors:
            p,q=dot(u,d),dot(v,d)
            low=min(p,q)
            radius2=magnitude2(d)
            upper2=radius2*(1+c)/2
            assert upper2>=0 and (low<=0 or low**2<=upper2)
            counts["all_direction_maximin_bounds"]+=1
            if det>0:
                left=p*p-2*c*p*q+q*q
                assert det*radius2-left==det*d[-1]**2
                counts["nondegenerate_ellipse_bounds"]+=1
                key="all_in_span_ellipses_sharp" if d[-1]==0 else "strict_ellipses_with_out_of_span_motion"
                counts[key]+=1
            if c==-1:
                assert q==-p
                counts["antipodal_cannot_jointly_descend"]+=1
        if c>-1:
            optimum=add(u,v)
            p=q=1+c
            assert dot(u,optimum)==dot(v,optimum)==p
            assert p>0 and magnitude2(optimum)*(1+c)/2==p**2
            counts["bisector_sharpness"]+=1
    return counts


def exact_opposed_mixtures():
    scope={"strict_joint":0,"exact_threshold_ties":0,"opposing_one_or_both":0}
    for c,x,y in product((Q(1,5),Q(1,2),Q(3,5),Q(4,5),Q(1)),
                            (Q(1,5),Q(1,2),Q(3,5),Q(1),Q(5,3),Q(2),Q(5)), (Q(1,2),Q(1),Q(2))):
        left,right=x-c*y,y-c*x
        assert (left>0 and right>0)==(c < x/y < 1/c)
        assert left**2 + right**2 + 2*c*left*right == (1-c*c)*(x*x-2*c*x*y+y*y)
        key=("strict_joint" if min(left,right)>0 else
             "exact_threshold_ties" if min(left,right)==0 else "opposing_one_or_both")
        scope[key]+=1
    return scope


def clipped_witness():
    u=(Q(1),Q(0))
    v=(Q(-3,5),Q(4,5))
    source=add(multiply(Q(8),u),v)
    ab=(Q(4),Q(2))
    ar=(Q(16),Q(1,2))
    b=add(multiply(ab[0],u),multiply(ab[1],v))
    r=add(multiply(ar[0],u),multiply(ar[1],v))
    reference=magnitude2(source)
    bounds=[reference/magnitude2(w) for w in (b,r)]
    assert magnitude2(u)==magnitude2(v)==1 and dot(u,v)==Q(-3,5)
    assert Q(1,8)<Q(1,2)**2 and Q(8)>Q(2)**2
    assert all(Q(1,4)**2 <= q <= Q(4)**2 for q in bounds)
    assert all(magnitude2(w)>Q(1,100000)**2 * sum(c)**2 for w,c in ((b,ab),(r,ar)))
    unnormalized_cross=dot(b,r)
    assert unnormalized_cross>0
    # Square the dot/cosine test to certify the normed candidate distance,
    # with no square-root approximation at the 0.02 engagement threshold.
    assert unnormalized_cross**2 < (1-Q(1,50)**2/2)**2 * magnitude2(b)*magnitude2(r)
    assert dot(u,b)>0>dot(v,b)
    return {"factor_norms":["8","1"],"cosine":"-3/5","balanced_effective_coefficient_ratio":"2",
            "native_squared_norm":str(reference),"candidate_rescale_squared":list(map(str,bounds)),
            "balanced_left_raw_normalized_factor_projection":str(dot(u,b)),
            "balanced_right_raw_normalized_factor_projection":str(dot(v,b)),
            "exact_cancellation_scales_and_engagement_guard_pass":True}


def policy_replay(root):
    known={"balance_e340.py":"e3a960f9a0efe99df49056715297492256e71e73c677d4748afdfed8aec723f0",
           "source_e340.py":"2865da51066c4742c1941b1e9d04952f153cfca03934088f220db7379c5c11f5",
           "LOCK_E340.json":"eef45eba3bbff60d758928b7a5d4a9bd514289d5f1b965955fe63fb98b5ee911"}
    for file,digest in known.items():
        assert sha256((root/file).read_bytes()).hexdigest()==digest
    lock=json.loads((root/"LOCK_E340.json").read_bytes())
    sys.path.insert(0,str(root.resolve()))
    from balance_e340 import ACTIVE, Gram, choose
    value=choose(Gram(64.,-24/5,1.,sqrt(277/5)),lock["instrument"])
    assert value.reason==ACTIVE and value.separation_relative>.02
    b=value.balanced
    assert b[0]*8-.6*b[1]>0>b[1]-.6*b[0]*8
    return {"pinned_tool_state":"active","norm_match_passes_in_frozen_policy":True,
            "balanced_auxiliary_increases_second_factor_at_first_order":True,
            "no_gradients_model_weights_or_held_outcomes_read":True}


def main():
    p=ArgumentParser()
    p.add_argument("--e340-source",type=Path)
    a=p.parse_args()
    out={"generated_only":True,"exact_vector_grid":exact_vector_grid(),"exact_mixtures":exact_opposed_mixtures(),
         "clipped_actual_policy_witness":clipped_witness()}
    if a.e340_source is not None:
        out["optional_E340_policy_replay"]=policy_replay(a.e340_source)
    print(json.dumps(out,sort_keys=True,indent=2))


if __name__=="__main__":
    main()
