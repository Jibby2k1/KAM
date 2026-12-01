import numpy as np

from kam.data.markov_counterfactuals import last_posterior, permute_euler_trail, transitions, triple
from kam.data.markov_induction import episodes, posterior_predictive


def test_euler_trail_preserves_transition_matrix_and_endpoints():
    rng=np.random.default_rng(49)
    source=np.array([0,1,2,0,2,1,0,1,0,2],dtype=np.int64)
    outcomes=[permute_euler_trail(source,3,rng) for _ in range(30)]
    assert any(not np.array_equal(row,source) for row in outcomes)
    for row in outcomes:
        assert row[0]==source[0] and row[-1]==source[-1]
        np.testing.assert_array_equal(transitions(row,3),transitions(source,3))


def test_matched_counterfactual_fixture():
    episodes_ = episodes(split="test",seed=283,batch=0,rows=32,states=8,width=64,concentration=.5)
    rng=np.random.default_rng(42)
    results=[triple(t[:-1],8,16,rng) for t in episodes_.symbols]
    assert sum(x is not None for x in results)>10
    p=next(x for x in results if x is not None)
    expected=posterior_predictive(p,np.full((8,8),.5))[:,-1]
    np.testing.assert_array_equal(last_posterior(p,8),expected)
    np.testing.assert_array_equal(expected[0],expected[1])
    assert not np.array_equal(expected[0],expected[2])
