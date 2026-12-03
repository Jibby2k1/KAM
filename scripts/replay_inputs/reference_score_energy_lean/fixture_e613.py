"""Exact rational replay on generated vectors and score fields."""

from fractions import Fraction as F
from itertools import product
import json
import random


def mat(rows):
    return tuple(tuple(F(x) for x in row) for row in rows)


def tr(a):
    return tuple(zip(*a, strict=True))


def dot(a, b):
    return sum(x*y for x,y in zip(a,b,strict=True))


def mul(a,b):
    columns = tr(b)
    return tuple(tuple(dot(row,col) for col in columns) for row in a)


def pair(a,b):
    return sum(dot(x,y) for x,y in zip(a,b,strict=True))


def diag(entries):
    return mat(tuple(tuple(x if j==i else 0 for j in range(len(entries))) for i,x in enumerate(entries)))


def gram(rows, weights):
    return mul(mul(tr(rows),diag(weights)),rows)


def scores(q,w,k):
    return mul(mul(q,w),tr(k))


def energy(s,p,q):
    return sum(a*b*x*x for a,row in zip(p,s,strict=True) for b,x in zip(q,row,strict=True))


def invert2(a):
    (x,y),(z,w) = a
    d = x*w-y*z
    return mat(((w/d,-y/d),(-z/d,x/d)))


def random_gauge_checks():
    generator = random.Random(613091)
    p = (F(1,2),F(1,3),F(1,6))
    q = (F(1,5),F(4,5))
    checked = 0
    for _ in range(96):
        x = mat(tuple(tuple(generator.randint(-9,9) for _ in range(2)) for _ in range(3)))
        y,w,c = (mat(tuple(tuple(generator.randint(-9,9) for _ in range(2)) for _ in range(2)))
                 for _ in range(3))
        a = mat(((F(generator.randint(1,12),3),F(generator.randint(-6,6),2)),
                 (0,F(generator.randint(1,10),4))))
        b = tr(mat(((F(generator.randint(1,9),2),F(generator.randint(-3,3),2)),
                   (0,F(generator.randint(1,7),2)))))
        ai,bi = invert2(a),invert2(b)
        assert mul(a,ai)==mul(b,bi)==diag((1,1))
        transformed = mul(mul(ai,w),tr(bi))
        sx,sy = mul(x,a),mul(y,b)
        s = scores(x,w,y)
        assert scores(sx,transformed,sy)==s
        mx,my = gram(x,p),gram(y,q)
        assert energy(s,p,q)==pair(w,mul(mul(mx,w),my))
        assert gram(sx,p)==mul(mul(tr(a),mx),a)
        assert gram(sy,q)==mul(mul(tr(b),my),b)
        assert pair(c,w)==pair(mul(mul(tr(a),c),b),transformed)
        checked += 1
    return checked


def singular_and_joint():
    eye = diag((1,1))
    active = diag((1,0))
    null = diag((0,1))
    hard = (F(1),F(0))
    assert pair(active,active)==pair(null,null)==1
    assert energy(scores(eye,active,eye),hard,hard)==1
    for signed in (-128,-1,0,1,128):
        w=diag((0,signed))
        assert energy(scores(eye,w,eye),hard,hard)==0 and pair(null,w)==signed
    eps=F(1,64)
    assert energy(scores(eye,null,eye),hard,hard)+eps*pair(null,null)==eps
    a=diag((128,128))
    b=diag((F(1,128),F(1,128)))
    moved = mul(invert2(a),active)
    moved_k = eye
    assert scores(mul(eye,a),moved,moved_k)==scores(eye,active,eye)
    assert pair(moved,moved)==F(1,128**2)
    assert eps*pair(moved,moved)!=eps*pair(active,active)
    # Separate gauges also transport the old identity. The reciprocal pair is an exact dot gauge.
    assert mul(mul(invert2(a),eye),tr(invert2(b)))==eye
    assert mul(mul(invert2(a),eye),tr(invert2(eye)))!=eye
    balanced=(F(1,2),F(1,2))
    offdiag=mat(((0,1),(1,0)))
    s=scores(eye,offdiag,eye)
    independent=energy(s,balanced,balanced)
    same=sum(s[i][i]**2 for i in range(2))/2
    opposite=sum(s[i][1-i]**2 for i in range(2))/2
    assert (same,independent,opposite)==(0,F(1,2),1)

    eps_rare = F(1,256**2)
    rare = scores(eye,diag((256,0)),eye)
    assert energy(rare,(eps_rare,1-eps_rare),hard)==1 and rare[0][0]==256

    columns=mat(((0,1),(1,0),(1,1),(-1,3)))
    n=len(columns)
    comparisons=tuple(tuple(a-b for a,b in zip(x,y,strict=True)) for i,x in enumerate(columns)
                      for j,y in enumerate(columns) if i!=j)
    direct=gram(comparisons,[F(1,n*(n-1))]*len(comparisons))
    square=gram(columns,[F(1,n)]*n)
    center=tuple(sum(col)/n for col in tr(columns))
    identity_formula=tuple(tuple(F(2*n,n-1)*(r-center[i]*center[j]) for j,r in enumerate(row))
                           for i,row in enumerate(square))
    assert direct==identity_formula
    return {"same_marginal_joint_energy_range":[str(same),str(opposite)],
            "independent_product_energy":str(independent),"same_raw_energy_distinct_score_energy":True,
            "unit_reference_energy_rare_score":256,
            "same_score_different_raw_energy_under_gauge":True,"isotropic_ridge_changes_metric":True,
            "zero_energy_uncovered_witnesses":5,"distinct_ordinal_contrast_moment_exact":True}


def dual():
    s=(F(2),F(3),F(0))
    c=(F(6),F(12),F(0))
    b=F(7)
    squared=sum((a/x)**2 for x,a in zip(s,c,strict=True) if x)
    assert squared==25
    tested=0
    for x in product((F(-2),F(-1,3),F(0),F(3,4),F(4)),repeat=3):
        energy_sq=sum((a*z)**2 for a,z in zip(s,x,strict=True))
        assert dot(c,x)**2<=energy_sq*squared
        tested += 1
    pos=tuple(b/5*(ci/si)/si if si else F(0) for ci,si in zip(c,s,strict=True))
    assert sum((si*xi)**2 for si,xi in zip(s,pos,strict=True))==b*b
    assert dot(c,pos)==35 and dot(c,tuple(-xi for xi in pos))==-35
    # No individual margin functional is covered, but their nonnegative sum is.
    a1=(F(6),F(0),F(8))
    a2=(F(0),F(12),F(-8))
    assert a1[-1]!=0 and a2[-1]!=0
    assert tuple(x+y for x,y in zip(a1,a2,strict=True))==c
    assert dot(a1,pos)+dot(a2,pos)==35
    for target in (-10**6,-1,0,1,10**6):
        null=(F(0),F(0),F(target,8))
        assert sum((si*xi)**2 for si,xi in zip(s,null,strict=True))==0 and dot(a1,null)==target
    return {"spectral_dual_enclosures":tested,"two_sharp_dual_endpoints":True,
            "uncovered_dual_can_cancel_in_nonnegative_aggregate":True}


print(json.dumps({"random_rational_product_and_gauge_checks":random_gauge_checks(),
                  **singular_and_joint(),**dual()},sort_keys=True,separators=(",",":")))
