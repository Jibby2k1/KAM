"""Audit the post-study symmetric relaxation using exact rational arithmetic."""
import argparse
from fractions import Fraction as F
from itertools import combinations
import json
from math import comb
from pathlib import Path


def contraction_limit(n, k, shared_count, cap):
    assert 1 <= shared_count < k and n >= 2 * k
    assert cap >= 0
    novel_count = k - shared_count
    outside = n - shared_count
    old_penalty = F(1, shared_count) + F(1, outside)
    novel_penalty = F(1, novel_count)
    y_unbounded = novel_penalty / (old_penalty + novel_penalty)
    old_contribution = min(y_unbounded, cap * F(outside, n - k))
    minimum_norm = k*k * (old_penalty * old_contribution**2
                           + novel_penalty * (1 - old_contribution)**2)
    slowest_possible_floor = 1 - F(4, 5) * k / minimum_norm
    return old_contribution, minimum_norm, slowest_possible_floor


def required_steps(residual_factor):
    residual = F(1)
    steps = 0
    while residual > F(1, 100):
        residual *= residual_factor
        steps += 1
    return steps


def verify_rational_controls():
    cells = 0
    supports = 0
    for n,k in ((8,2),(8,3),(8,4),(12,3),(12,4),(12,5),(16,4)):
        for shared in range(1, k):
            for cap in (F(0), F(1,100), F(1,20), F(1,4), F(3,4), F(1)):
                y,norm,factor = contraction_limit(n,k,shared,cap)
                u = [y*k/shared]*shared + [-y*k/(n-shared)]*(n-shared)
                novel = [(1-y)*k/(k-shared)]*(k-shared)
                assert sum(u) == 0 and sum(u[:shared]+novel)/k == 1
                assert sum(x*x for x in u+novel) == norm
                observed = max(abs(sum(u[i] for i in ids)/k)
                               for ids in combinations(range(n),k))
                assert observed == y * F(n-k,n-shared) <= cap
                assert 0 <= factor < 1
                assert required_steps(factor) <= required_steps(1-F(4,5)*F(k-shared,k))
                cells += 1
                supports += comb(n,k)
    return cells,supports


def main(receipt):
    cells,supports=verify_rational_controls()
    result=json.loads(receipt.read_text())
    for row in result["rows"]:
        cap=F(str(row["cap"]))
        _,norm,rate=contraction_limit(32,8,7,cap)
        optimized=row["minimum"]
        assert optimized["limit_norm"]**2 + 1e-8 >= float(norm)
        assert optimized["steps"] >= required_steps(rate)
    rows=[]
    for cap in (F(0),F(1,100),F(1,20),F(1,10),F(1,4),F(1)):
        y,norm,factor=contraction_limit(32,8,7,cap)
        rows.append([str(cap),str(y),str(norm),required_steps(factor)])
    assert rows[1][3]==43 and rows[2][3]==40
    print(json.dumps({"exact_cells":cells,"exact_uniform_supports":supports,
                      "columns":["cap","attaining_shared_contribution","minimum_norm_squared","fastest_possible_steps"],
                      "one_novel_of_eight":rows,"study_cells_checked":len(result["rows"])}, indent=2))


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("receipt",type=Path)
    main(parser.parse_args().receipt)
