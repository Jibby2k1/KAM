"""Independent exact/sampled fixtures for the finite coupled certificate."""
from decimal import Context, ROUND_CEILING, ROUND_FLOOR
from fractions import Fraction as F
import json
from math import exp, tanh

import numpy as np

from box_e745 import support_upper
from coupled_e747 import certify, upper_bounds
from radius_e704 import DECIMAL_PRECISION


def array(value):
    return np.asarray(value, dtype="<f8")


ctx = (Context(prec=DECIMAL_PRECISION, rounding=ROUND_FLOOR),
       Context(prec=DECIMAL_PRECISION, rounding=ROUND_CEILING))
rows = ((F(-1),), (F(-1),), (F(1),), (F(1),))
c = (F(1), F(-11, 10), F(1), F(-11, 10))
r = F(3, 10)
for anchor in (F(-1), F(0), F(1)):
    assert support_upper(c, [abs(row[0] - anchor) for row in rows], r, ctx) >= 0
bounds = upper_bounds(rows, c, r, ctx)
assert max(bounds) < 0
for sample in range(-100, 101):
    query = float(r) * sample / 100
    truth = sum(float(ci) * exp(float(row[0]) * query) for ci, row in zip(c, rows, strict=True))
    assert truth <= float(min(bounds))

target = array([.25, .15])
vertical = array([0., 1.])
made = certify(array([[-1.], [1.]]), array([[-1., 0.], [1., 0.]]),
               array([[1., 0.], [0., 1.]]), array([.5, .5]), 1., target, (target, vertical), .5)
assert not any(made[0]) and not any(made[1]) and all(made[2]) and all(made[3])
assert tanh(.5) * .25 > .9 * (.25**2 + .15**2)
assert .15 > .1 * float(np.linalg.norm(target))
print(json.dumps({"coupled_cancellation_checked_grid_queries": 201,
                  "independent_box_unresolved": True,
                  "tangent_residual_improves_on_target_direction": True},
                 separators=(",", ":"), sort_keys=True))
