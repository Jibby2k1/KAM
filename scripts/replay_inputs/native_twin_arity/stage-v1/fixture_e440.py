"""Independent finite checks on arity, pair counts and clustered effect estimates."""
from fractions import Fraction
from itertools import permutations
from math import comb

import numpy as np

from metrics_e440 import Twin, arithmetic, bootstrap, common_weights, random_floor, statistic


for p in range(1, 4):
    for q in range(1, 4):
        def favorable(pmt):
            return set(pmt[:p]) == set(range(p))
        all_order = list(permutations(range(p + q)))
        fraction = Fraction(sum(map(favorable, all_order)), len(all_order))
        assert fraction == Fraction(1, comb(p + q, p))
        assert random_floor({(p, q): 1})['exact_fraction'] == str(fraction ** 2)

# The common support row is irrelevant to exclusive ranks despite its high score.
twins = [Twin(0, 1, (0, 1, 4), (2, 3, 4), 'g1', 'd1')]
offsets = np.array([0, 5, 10])
scores = np.array([[4, 5, 0, 1, 99, 0, 1, 4, 5, 99],
                   [4, 5, 0, 1, 99, 4, 5, 0, 1, 99],
                   [4, 5, 0, 4, 99, 0, 1, 4, 5, 99]])
match = arithmetic(scores, offsets, twins)[:, 0]
assert match.tolist() == [[1, 1, 1, 1, 0], [0, .5, 1, 0, 0], [0, .875, 0, 1, .125]]
other = [Twin(i, 9 + i, (0, 1), (2, 3), f'g{i%3}', f'd{i}') for i in range(9)]
assert common_weights(other, other[:5]) == {(2, 2): 5}
assert common_weights(other, other[:4]) == {}
values = np.full((5, len(other), 5), .125)
point, sample, live, groups = bootstrap(values, other, {(2, 2): 1}, np.random.default_rng(13), draws=500)
assert groups == 3 and live.all() and np.allclose(sample, .125) and np.allclose(point, .125)
assert np.allclose(statistic(point, sample, live)['metrics']['strict_twin']['crossed_paired95_pp'], [12.5, 12.5])
print('PASS E440 exact pair arithmetic, all exclusive orderings, query-blind symmetry, and joint bootstrap')
