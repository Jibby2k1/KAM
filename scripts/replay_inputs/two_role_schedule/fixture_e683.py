"""Independent exact finite test of the two-role support certificate."""
from fractions import Fraction as F
from itertools import combinations, product

from fit_e683 import canonical, probability_support


ROSTERS = tuple(combinations(range(4), 2))
sharp = ((F(3,4),-F(3,4)), (F(5,4),-F(5,4)), (-F(5,4),F(5,4)), (-F(3,4),F(3,4)))
positive_gap = ((F(3,4),F(3,4)), (F(5,4),-F(5,4)), (-F(5,4),F(5,4)), (-F(3,4),-F(3,4)))
within = probability_support(positive_gap, ROSTERS)
assert {within[0][r] for r in ROSTERS} == {(4, -1),(-1,4),(-4,1),(1,-4),(0,0)}
assert max(map(min, within[0].values())) == 0
assert within[3][0] == F(3,2) and within[4] == F(1,2)
assert probability_support(sharp, ROSTERS)[3][0] == 0

checks = 0
for a,b,c,d in product(range(-2,3), repeat=4):
    roster = ((F(a),F(b)), (-F(a),-F(b)), (F(c),F(d)), (-F(c),-F(d)))
    result = probability_support(roster, ROSTERS)
    vertices, _, p, best, dual, *_ = result
    assert all(0 <= value <= 1 for value in p) and sum(p) == 2
    assert max(dual*x + (1-dual)*y for x,y in vertices.values()) == best[0]
    checks += 1
print(canonical({"generated": True, "matched_marginal_cases": checks, "positive_gap_pure": "0",
                 "positive_gap_fractional": "3/2", "positive_gap_dual_weight": "1/2",
                 "two_fractional_gadgets": sum(0 < a < 1 for a in within[2])}).decode(), end="")
