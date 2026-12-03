"""Outward finite chart exclusion with exact dyadic source operands."""
from dataclasses import dataclass
from decimal import Context, ROUND_CEILING, ROUND_FLOOR
from fractions import Fraction as F
import math

import numpy as np

from radius_e704 import DECIMAL_PRECISION, _exp_negative_bounds, exact_words, sqrt_upper

RADII = (1,2,4)
MIN_TARGET_SQ = F(1,10**12)
MAX_ENCLOSED_POSITIVE_EXPONENT = F(512)


@dataclass(frozen=True)
class Bracket:
    factors: tuple[int, ...]
    zero_shift_excluded: tuple[bool, ...]
    any_shift_excluded: tuple[bool, ...]
    eligible: bool
    unconcluded_references: tuple[int, ...]
    tested_references: int


def need(check, why):
    if not check:
        raise ValueError("e745-" + why)


def positive_exp_upper(x, contexts):
    need(0 <= x <= MAX_ENCLOSED_POSITIVE_EXPONENT, "positive-exp-fence")
    _, upper = _exp_negative_bounds(x.numerator,x.denominator,*contexts)
    need(upper > 0, "finite-positive-exponential-upper")
    return upper


def support_upper(coefficients, widths, radius, contexts):
    total=F(0)
    for coefficient,width in zip(coefficients,widths,strict=True):
        if coefficient == 0:
            continue
        exponent=width*radius
        if exponent > MAX_ENCLOSED_POSITIVE_EXPONENT:
            return None
        upper=positive_exp_upper(exponent,contexts)
        total += coefficient*(upper if coefficient > 0 else 1/upper)
    return total


def cert(chart, values, projection, stock, mass, target, beta):
    arrays = (chart,values,projection,stock,target)
    need(all(type(a) is np.ndarray and a.dtype == np.dtype("<f8") and np.isfinite(a).all() for a in arrays)
         and chart.ndim == values.ndim == projection.ndim == 2 and target.ndim == stock.ndim == 1
         and len(stock)==len(chart)==len(values)>1 and projection.shape==(len(target),values.shape[1])
         and chart.shape[1]>0 and np.all(stock>0.) and float(mass)>0
         and math.isfinite(float(mass)) and math.isfinite(float(beta)), "finite-represented-projections")
    tw,ts = exact_words(target)
    target_sq = F(int(tw@tw),ts*ts)
    if target_sq <= MIN_TARGET_SQ:
        return Bracket(RADII,(False,)*3,(False,)*3,False,(0,)*3,0)
    v,vs = exact_words(values)
    proj,ps = exact_words(projection)
    pw,_ = exact_words(stock)
    q,qs = exact_words(chart)
    w = v@(proj.T@tw)
    scale = vs*ps*ts
    stock_sum=int(pw.sum())
    mu=F(int(pw@w),stock_sum*scale)
    theta=mu+F(9,10)*target_sq/F(float(mass))
    coefficients=tuple(F(int(p),stock_sum)*(F(int(value),scale)-theta)
                       for p,value in zip(pw,w,strict=True))
    need(sum(coefficients) < 0, "exact-witness-threshold-exceeds-stock-mean")
    references=(None,int(np.argmax(stock)),
                max(range(len(stock)),key=coefficients.__getitem__),
                min(range(len(stock)),key=coefficients.__getitem__))
    unique=tuple(dict.fromkeys(references))
    roots=[]
    for anchor in unique:
        delta=q if anchor is None else q-q[anchor]
        squared=(delta*delta).sum(axis=1)
        widths=tuple(sqrt_upper(F(int(u),qs*qs)) for u in squared)
        need(all(width**2 >= F(int(word),qs*qs) for width,word in zip(widths,squared,strict=True)),
             "exact-outward-row-distance")
        roots.append(widths)
    bound_contexts=(Context(prec=DECIMAL_PRECISION,rounding=ROUND_FLOOR),
                    Context(prec=DECIMAL_PRECISION,rounding=ROUND_CEILING))
    initial=F(abs(float(beta)))
    without,with_shift,unresolved=[],[],[]
    for factor in RADII:
        used=[support_upper(coefficients,widths,initial*factor,bound_contexts) for widths in roots]
        without.append(used[0] is not None and used[0] < 0)
        with_shift.append(any(x is not None and x < 0 for x in used))
        unresolved.append(sum(x is None for x in used))
    need(all(not b or a for a,b in zip(with_shift,with_shift[1:]))
         and all(not b or a for a,b in zip(without,without[1:]))
         and all(not a or b for a,b in zip(without,with_shift,strict=True)),
         "wider-radius-and-independent-reference-monotonicity")
    return Bracket(RADII,tuple(without),tuple(with_shift),True,tuple(unresolved),len(unique))
