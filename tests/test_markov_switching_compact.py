from itertools import product

import numpy as np

from kam.data.markov_switching import draw, weighted_switch_predictive
from kam.data.markov_switching_compact import compact_switch_predictive


def test_folding_future_regimes_matches_all_binary_histories():
    tokens = np.asarray(list(product((0, 1), repeat=8)))
    reference = weighted_switch_predictive(tokens, 2, .5, (0, 3, 6, 12))
    folded = compact_switch_predictive(tokens, 2, .5, (0, 3, 6, 12))
    for a, b in zip(reference, folded, strict=True):
        np.testing.assert_allclose(a, b, atol=2e-15, rtol=0)
    assert (folded[1][:, 0] > 0).all()


def test_folding_preserves_long_multistate_posteriors_and_stationary_prefix():
    switches = tuple(range(32, 97))
    data = draw(48117, 32, 384, 8, .15, switches, retained=.35)
    prefix = data.symbols[:, :-1]
    reference = weighted_switch_predictive(prefix, 8, .15, switches, retained=.35)
    compact = compact_switch_predictive(prefix, 8, .15, switches, retained=.35)
    for a, b in zip(reference, compact, strict=True):
        np.testing.assert_allclose(a, b, atol=8e-14, rtol=0)
    assert (compact[1][:, :32] == 0).all()
    prefix_result = compact_switch_predictive(prefix[:, :128], 8, .15, switches, .35)
    for a, b in zip(prefix_result, compact, strict=True):
        np.testing.assert_array_equal(a, b[:, :128])
