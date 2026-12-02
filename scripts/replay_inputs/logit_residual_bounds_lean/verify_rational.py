"""Exact independent checks in exponentiated-logit coordinates."""
from fractions import Fraction as F
import json


def normalize(weights):
    return [w/sum(weights) for w in weights]


def nll_exp(weights):
    return sum(weights)/weights[0]


def contrast_exp(w00, w10, w01, w11):
    return nll_exp(w10)*nll_exp(w01)/(nll_exp(w00)*nll_exp(w11))


def centered_multiplier(base, actual):
    raw = [a/b for a,b in zip(actual,base)]
    return [r/raw[0] for r in raw]


def strict_winner(weights):
    return weights[0] > max(weights[1:])


def interaction_fixture():
    w00, w10, w01, w11 = (list(map(F, row)) for row in ([2,3,3],[2,1,3],[2,3,1],[3,1,F(3,2)]))
    add = [a*b/c for a,b,c in zip(w10,w01,w00)]
    centered = centered_multiplier(add,w11)
    shift = nll_exp(w11)/nll_exp(add)
    assert shift == sum(p*r for p,r in zip(normalize(add),centered))
    assert min(centered) < shift < max(centered)
    i_obs, i_add = contrast_exp(w00,w10,w01,w11), contrast_exp(w00,w10,w01,add)
    assert i_obs == i_add/shift
    shifted = [[w*k for w in row] for row,k in zip((w00,w10,w01,w11), map(F,[3,4,5,6]))]
    z00,z10,z01,z11 = shifted
    add_shifted = [a*b/c for a,b,c in zip(z10,z01,z00)]
    assert centered_multiplier(add_shifted,z11) == centered and contrast_exp(*shifted) == i_obs
    return {'loss_shift_exp_ratio': str(shift), 'gold_centered_multiplier_range': [str(min(centered)),str(max(centered))],
            'observed_interaction_exp': str(i_obs), 'additive_interaction_exp': str(i_add),
            'gauge_replay_exact': True}


def winner_fixture():
    base = list(map(F,[10,4,2]))
    values = [F(249,100), F(5,2), F(251,100)]
    checks = [strict_winner([base[0],base[1]*v,base[2]]) for v in values]
    assert checks == [True,False,False]
    return {'strict_win_below_at_above_exact_margin':checks}


def sharpness_fixture():
    exp_d = F(5)
    targets = [F(1001,1000), F(2), F(4999,1000)]
    mass = [(z-1)/(exp_d-1) for z in targets]
    assert all(0<p<1 for p in mass)
    actual = [nll_exp([1-p, p*exp_d])/nll_exp([1-p,p]) for p in mass]
    assert actual == targets
    return {'competitor_probabilities': list(map(str,mass)), 'realized_loss_change_exp': list(map(str,actual)),
            'endpoint_exp_range': ['1',str(exp_d)]}


if __name__ == '__main__':
    print(json.dumps({'interaction_and_gauge':interaction_fixture(), 'strict_margin':winner_fixture(),
                      'two_class_sharpness':sharpness_fixture()}, indent=2,sort_keys=True))
