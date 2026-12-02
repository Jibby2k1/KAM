"""Exact stopping and calibration arithmetic for the registered DREAM replay."""
from fractions import Fraction as F
from itertools import combinations
from math import exp, expm1, fsum, lgamma, log, log1p


VIEW_ORDER=tuple("letter-"+x for x in ("012","120","201","021","102","210"))
PAIRS=tuple(combinations(range(3),2))


def center(values):
    mean=sum(values)/3
    return tuple(x-mean for x in values)


def initial_mean(views):
    return center(tuple(sum(row[j] for row in views[:3])/3 for j in range(3)))


def fit_slope(question_views):
    cross=F(0)
    square=F(0)
    for views in question_views:
        observed=initial_mean(views)
        square+=3*sum(x*x for x in observed)
        for actual in views[3:]:
            cross+=sum(x*y for x,y in zip(observed,center(actual),strict=True))
    return max(F(1,4),min(F(4),cross/square)) if square else F(1)


def predicted(views,beta):
    first=initial_mean(views)
    return tuple(beta*x for x in first),max(F(1),*map(abs,first))


def normalized_remaining_errors(views,beta):
    guess,scale=predicted(views,beta)
    return tuple(
        max(abs(sum(((views[i][l]-views[i][r])-(guess[l]-guess[r]))
                    for i in range(stage,6)))/(6*scale) for l,r in PAIRS)
        for stage in (3,4,5))


def conformal(group_scores):
    if not group_scores:
        raise ValueError("no_registered_calibration_groups")
    # Equivalent to ceil(.99*(n+1)) without floating-point rounding.
    rank=(99*(len(group_scores)+1)+99)//100
    return rank,sorted(group_scores)[rank-1] if rank<=len(group_scores) else None


def first_max(values):
    return max(range(len(values)),key=values.__getitem__)


def safe_winner(proxy,radius):
    w=first_max(proxy)
    for rival in range(3):
        gap=proxy[w]-proxy[rival]
        if (rival<w and gap<=radius) or (rival>w and gap<radius):
            return None
    return w


def act(get_view,beta,radius):
    observed=[get_view(i) for i in range(3)]
    guess,normalizer=predicted(observed,beta)
    sums=tuple(map(sum,zip(*observed,strict=True)))
    for stage in (3,4,5):
        if radius is not None:
            proxy=tuple(x+(6-stage)*p for x,p in zip(sums,guess,strict=True))
            # Work with unaveraged scores. The calibrated radius is on the mean.
            w=safe_winner(proxy,6*radius*normalizer)
            if w is not None:
                return w,stage
        actual=get_view(stage)
        sums=tuple(a+b for a,b in zip(sums,actual,strict=True))
    return first_max(sums),6


def upper_exact(errors,n):
    """Upper one-sided 95% Clopper–Pearson bound via the exact binomial CDF."""
    if not 0<=errors<=n or n<=0:
        raise ValueError("invalid_complete_group_census")
    if errors==n:
        return 1.
    if errors==0:
        return -expm1(log(.05)/n)
    weights=tuple(lgamma(n+1)-lgamma(i+1)-lgamma(n-i+1) for i in range(errors+1))
    lo,hi=0.,1.
    for _ in range(65):
        p=(lo+hi)/2
        if p==lo or p==hi:
            break
        cdf=fsum(exp(w+i*log(p)+(n-i)*log1p(-p)) for i,w in enumerate(weights))
        if cdf>.05:
            lo=p
        else:
            hi=p
    return hi
