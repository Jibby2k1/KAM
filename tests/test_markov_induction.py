import numpy as np
import pytest

from kam.data.markov_induction import episodes, posterior_predictive, posterior_unigram


def test_predictive_count_order_and_prior():
    sequence = np.array([[0, 1, 0, 1, 1], [0, 0, 1, 1, 0]])
    alpha = np.array([[1., 2.], [3., 1.]])
    posterior = posterior_predictive(sequence, alpha)
    np.testing.assert_allclose(posterior[0], [[1/3, 2/3], [3/4,1/4], [1/4,3/4], [4/5,1/5], [4/6,2/6]])
    np.testing.assert_allclose(posterior[1], [[1/3, 2/3], [2/4,2/4], [3/4,1/4], [3/5,2/5], [2/5,3/5]])
    np.testing.assert_allclose(posterior.sum(axis=-1), 1.)
    np.testing.assert_allclose(posterior_unigram(sequence,2)[0,0], [2/3,1/3])


def test_suffix_mutation_leaves_earlier_predictions_equal():
    x = np.array([[2,1,2,2,0,0],[0,1,2,1,2,2]])
    alternate = x.copy()
    alternate[:, 3:] = (x[:,3:] + 1) % 3
    alpha = np.full((3,3), .5)
    result = posterior_predictive(x,alpha)
    edited = posterior_predictive(alternate,alpha)
    np.testing.assert_array_equal(result[:,:3], edited[:,:3])
    np.testing.assert_array_equal(result[:,:3], posterior_predictive(x[:,:3],alpha))


def test_shard_replay_and_distinct_generating_matrices():
    config = dict(seed=91, batch=0, states=5, width=64, rows=7, concentration=.5)
    splits = [episodes(split=s,**config) for s in ("train","validation","test","shifted-test")]
    replay = episodes(split="train", **config)
    np.testing.assert_array_equal(splits[0].symbols,replay.symbols)
    np.testing.assert_array_equal(splits[0].transition,replay.transition)
    assert len({i for p in splits for i in p.matrix_ids()}) == 4*config["rows"]
    assert len(set(replay.matrix_ids()) & set(episodes(split="train",**{**config,"batch":1}).matrix_ids())) == 0
    assert all(x.symbols.min() >= 0 and x.symbols.max() < config["states"] for x in splits)


def test_inappropriate_priors_or_states_fail():
    with pytest.raises(ValueError):
        posterior_predictive(np.array([[0]]),np.zeros((2,2)))
    with pytest.raises(ValueError):
        posterior_predictive(np.array([[2]]),np.ones((2,2)))
    with pytest.raises(ValueError):
        episodes(split="overlap",seed=0,batch=0,states=2,width=1,rows=1,concentration=.5)
