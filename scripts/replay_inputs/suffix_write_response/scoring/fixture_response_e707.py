"""Test E707 finite signed scoring on exact generated toy outputs."""

import numpy as np

from response_e707 import family_draws, signed_components, target_margins


def fixture():
    baseline = np.array([[[9., 6., 4.]]])
    # The third choice becomes strongest only at the positive endpoint.
    minus = np.array([[[8., 6., 4.]]])
    plus = np.array([[[10., 6., 11.]]])
    ids = np.array([[0]])
    refit_rival = np.array([[1]])
    m0, a0, r0 = target_margins(baseline, ids, refit_rival)
    mm, am, rm = target_margins(minus, ids, refit_rival)
    mp, ap, rp = target_margins(plus, ids, refit_rival)
    assert r0.item() == rm.item() == 1 and rp.item() == 2
    smooth = signed_components(m0, mm, mp)
    actual = signed_components(a0, am, ap)
    assert smooth["odd"].item() == 1 and smooth["even"].item() == 0
    assert actual["odd"].item() == -1.5 and actual["even"].item() == -2.5
    assert actual["plus_minus_refit"].item() == -4

    effects = np.array([[[3., 6.], [1., 2.], [2., 4.]],
                        [[1., 2.], [2., 4.], [0., 0.]],
                        [[1., 2.], [2., 4.], [4., 8.]]])
    eligible = np.array([[True, True, False], [False, True, True], [True, False, True]])
    draws = np.array([[1, 1, 1], [1, 0, 2], [0, 1, 2]])
    actual, failed = family_draws(effects, eligible, draws)
    assert not failed.any()
    assert np.allclose(actual, np.array([[11/6,11/3], [2.,4.], [17/9,34/9]]), atol=1e-15)
    stopped, failed = family_draws(effects, eligible, np.array([[3, 0, 0]]))
    assert stopped is None and np.array_equal(failed, np.array([[False, True, False]]))
    return True


if __name__ == "__main__":
    assert fixture()
    print("Exact generated checks passed.")
