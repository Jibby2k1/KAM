"""Independent generated fixtures for the finite additive-cue identity."""
from fractions import Fraction as F
import json


def fixture(base, a, b):
    wa = [v*s for v, s in zip(base, a)]
    wb = [v*s for v, s in zip(base, b)]
    wab = [v*s for v, s in zip(wa, b)]
    z, za, zb, zab = (sum(w) for w in (base, wa, wb, wab))
    ratio = F(za*zb, z*zab)
    covariance = F(zab, z) - F(za, z)*F(zb, z)
    assert (ratio > 1, ratio == 1, ratio < 1) == (covariance < 0, covariance == 0, covariance > 0)
    winner = [w[0] > max(w[1:]) for w in (base, wa, wb, wab)]
    return {'partitions': list(map(str, (z, za, zb, zab))), 'loss_ratio': str(ratio),
            'weighted_covariance': str(covariance), 'strict_winner': winner,
            'hard_interaction': winner[3] - winner[1] - winner[2] + winner[0]}


if __name__ == '__main__':
    a = [1, F(1,3), 1]
    b = [1, 1, F(1,3)]
    nll = fixture([1,3,3], a, b)
    joint = fixture([2,3,3], a, b)
    no_interaction = fixture([2,3,3], [1,1,1], b)
    same_distractor = fixture([2,3,3], a, a)
    assert nll['loss_ratio'] == '25/21'
    assert joint['loss_ratio'] == '9/8' and joint['strict_winner'] == [False,False,False,True]
    assert no_interaction['loss_ratio'] == '1' and F(same_distractor['loss_ratio']) < 1
    print(json.dumps({'distinct_distractors_nll': nll, 'distinct_distractors_joint_only': joint,
                      'one_constant_cue': no_interaction, 'same_distractor': same_distractor},
                     indent=2, sort_keys=True))
