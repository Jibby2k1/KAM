"""Exact rational water-filling for forward-KL top-k exclusion."""

from fractions import Fraction


def probability(values):
    p = tuple(Fraction(x) for x in values)
    if len(p) < 2 or min(p) <= 0 or sum(p) != 1:
        raise ValueError("finite strictly positive normalized probability required")
    return p


def strongest(p, target, k):
    if type(target) is not int or type(k) is not int or not 0 <= target < len(p) or not 1 <= k < len(p):
        raise ValueError("valid target and k smaller than the bank required")
    others = (i for i in range(len(p)) if i != target)
    return tuple(sorted(others, key=lambda i:(-p[i],i))[:k])


def fixed_roster(p, target, chosen):
    """Return the exact level, projected probabilities and strictly raised rivals."""
    p = probability(p)
    chosen = tuple(chosen)
    if (type(target) is not int or not 0 <= target < len(p) or not chosen or
        any(type(i) is not int or not 0 <= i < len(p) or i == target for i in chosen)
        or len(set(chosen)) != len(chosen)):
        raise ValueError("nonempty proper rival set required")
    mass = p[target]
    count = 1
    level = mass
    raised = []
    for i in sorted(chosen,key=lambda i:(p[i],i)):
        if p[i] >= level:
            break
        mass += p[i]
        count += 1
        level = mass/count
        raised.append(i)
    q = tuple(level if i == target else max(p[i],level) if i in chosen else p[i] for i in range(len(p)))
    if (sum(q) != 1 or min(q) <= 0 or level+sum(max(0,level-p[i]) for i in chosen) != p[target]
        or set(raised) != {i for i in chosen if p[i] < level}):
        raise ArithmeticError("independent exact pool mass check")
    return level,q,tuple(raised)


def closest(p, target, k):
    p = probability(p)
    chosen = strongest(p,target,k)
    return chosen, *fixed_roster(p,target,chosen)


def ordinal_topk(p, k):
    return tuple(sorted(range(len(p)),key=lambda i:(-p[i],i))[:k])


def strict_approximation(q, target, chosen, power):
    if type(power) is not int or power < 1:
        raise ValueError("positive dyadic approach ordinal required")
    t = q[target]/2**power
    return tuple(x-t if i == target else x+t/len(chosen) if i in chosen else x for i,x in enumerate(q))
