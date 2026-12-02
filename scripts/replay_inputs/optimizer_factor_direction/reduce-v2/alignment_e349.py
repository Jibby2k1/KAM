"""Independent deterministic direction accounting for the eight E349 updates."""
from math import isfinite, sqrt

import numpy as np


RESOLUTION = 1e-7
SMALL_NORM = 1e-12
SURFACES = ('auxiliary', 'complete_objective', 'actual_AdamW_step')
STATES = ('downhill', 'uphill', 'near-zero', 'undefined')
SAMPLES = (0, 15, 63, 255, 511, 767, 1023, 1535)
FIELDS = ('factor_0', 'factor_1', 'scalar_task')


def require(value, label):
    if not value:
        raise ValueError(label)


def array(value):
    a = np.asarray(value, dtype=np.float64)
    require(a.ndim == 1 and len(a) > 0 and np.isfinite(a).all(), 'invalid_detached_encoder_vector')
    return a


def inner(a, b):
    require(a.shape == b.shape, 'detached_encoder_vector_shape_changed')
    return float(np.sum(a * b, dtype=np.float64))


def norm(x):
    return sqrt(inner(x, x))


def cosine(u, v):
    su, sv = norm(u), norm(v)
    if min(su, sv) <= SMALL_NORM:
        return None
    c = inner(u, v) / (su * sv)
    require(isfinite(c) and -1.00000000001 <= c <= 1.00000000001, 'invalid_direction_cosine')
    return min(1., max(-1., c))


def sign(c):
    if c is None:
        return 'undefined'
    if c > RESOLUTION:
        return 'downhill'
    if c < -RESOLUTION:
        return 'uphill'
    return 'near-zero'


def align(g0, g1, scalar, ref, aux, total, negative_step, *, weights=None, alpha=.25):
    g0, g1, scalar, ref, aux, total, negative_step = (
        array(w) for w in (g0, g1, scalar, ref, aux, total, negative_step))
    require(all(x.shape == g0.shape for x in (g1,scalar,ref,aux,total,negative_step)),
            'detached_encoder_parameter_order_changed')
    expected = scalar + alpha * aux
    err = norm(total - expected)
    cap = 1e-7 + 5e-5 * max(norm(total), norm(expected))
    require(err <= cap, 'actual_FP32_gradient_differs_from_the_detached_composition')
    native_expected = g0 + g1
    native_diff = norm(ref-native_expected)
    require(native_diff <= 1e-7 + 5e-5 * max(norm(ref), norm(native_expected)),
            'native_auxiliary_combined_factor_VJP_differs')
    gram_aux = native_expected if weights is None else weights[0]*g0 + weights[1]*g1
    aux_err = norm(aux-gram_aux)
    require(aux_err <= 1e-7 + 5e-5 * max(norm(aux),norm(gram_aux)),
            'applied_auxiliary_VJP_differs_from_analytical_allocation')
    a, b = norm(g0), norm(g1)
    bisector = g0/a + g1/b if min(a,b) > SMALL_NORM else np.zeros_like(g0)
    outputs = {}
    for name, u in zip(SURFACES,(aux,total,negative_step),strict=True):
        angles = {n:cosine(v,u) for n,v in zip(FIELDS,(g0,g1,scalar),strict=True)}
        outputs[name] = {'rate_direction_norm':norm(u), 'cosines':angles,
                         'factor_signs':[sign(angles[x]) for x in FIELDS[:2]]}
    analytic = [cosine(x,gram_aux) for x in (g0,g1)]
    return {'directions':outputs,'factor_gradient_cosine':cosine(g0,g1),
            'normalized_factor_alignment_to_scalar':[cosine(x,scalar) for x in (g0,g1)],
            'factor_norms':[a,b],'native_auxiliary_norm':norm(ref),
            'analytic_applied_auxiliary_factor_cosines':analytic,
            'analytic_applied_matches_measured_sign':[
                sign(s) == r for s,r in zip(analytic,outputs['auxiliary']['factor_signs'],strict=True)],
            'equal_effective_length_counterfactual_cosines':[cosine(x,bisector) for x in (g0,g1)],
            'applied_minus_analytical_L2':aux_err,'combined_minus_component_L2':err,'combined_L2_cap':cap,
            'native_minus_component_L2':native_diff}


def outcome(contact):
    if 'undefined' in contact:
        return 'undefined'
    return 'both-downhill' if contact == ['downhill']*2 else 'other'


def count_transitions(rows, before, after):
    names = ('both-downhill','other','undefined')
    result = {a:{b:0 for b in names} for a in names}
    for row in rows:
        states = row['directions']
        a,b = [outcome(states[n]['factor_signs']) for n in (before,after)]
        result[a][b] += 1
    return result
