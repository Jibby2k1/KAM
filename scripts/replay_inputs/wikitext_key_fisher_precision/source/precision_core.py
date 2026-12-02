"""Matched key endpoints, precise forward derivatives and aggregate diagnostics."""
from contextlib import contextmanager
from math import cos, sin
from types import MethodType

import torch
from torch.nn.attention import SDPBackend, sdpa_kernel
from torch.nn.functional import log_softmax

from context_qk import norm_preserving_silu
from fisher_core import edits, forward as e257_forward, need, predict
from probe_e257 import key_limits
from run_e249 import raw_equal


@contextmanager
def first_layer(net, replacement=None):
    unit = net.blocks[0].attn
    original = unit.conditioned
    seen = []

    def hook(_, q, k, v):
        need(not seen, 'Expected exactly one conditioned QKV at layer zero')
        actual = original(q, k, v)
        seen.append((k, *actual))
        return actual if replacement is None else replacement(actual)

    need('conditioned' not in unit.__dict__, 'Preexisting layer-zero intervention')
    unit.conditioned = MethodType(hook, unit)
    try:
        yield seen
    finally:
        del unit.conditioned


def native(net, x, pos, replacement=None, capture=False):
    backend = SDPBackend.FLASH_ATTENTION if x.is_cuda else SDPBackend.MATH
    with sdpa_kernel(backend), torch.inference_mode(), torch.autocast(x.device.type, dtype=torch.bfloat16):
        if not capture and replacement is None:
            return net(x)[:, pos, :], None
        with first_layer(net, replacement) as seen:
            z = net(x)[:, pos, :]
        need(len(seen) == 1 and all(t.dtype == torch.bfloat16 for t in seen[0]), 'Native key geometry changed')
        return z, seen[0]


def math_scores(net, x, pos, base=None, keys=None):
    """Caller owns autograd context for the ordinary, forward and reverse calls."""
    with sdpa_kernel(SDPBackend.MATH), torch.autocast(x.device.type, enabled=False):
        if base is None:
            return net(x)[:, pos, :]
        q, _, v = base
        with first_layer(net, lambda _: (q, keys, v)) as seen:
            z = net(x)[:, pos, :]
        need(len(seen) == 1 and z.dtype == torch.float32, 'FP32 instrumented math stack not exercised')
        return z


def angular_coordinates(raw, anchor, noise):
    k = anchor.float()
    radius = torch.linalg.vector_norm(k, dim=-1, keepdim=True)
    axis = k / radius.clamp_min(1e-8)
    # Apply the original shape to the original BF16 raw values, including its
    # final cast. Both lanes therefore use the very same widened direction.
    raw_directions = (norm_preserving_silu(raw).float() - raw.float(), noise.float())
    directions = []
    norms = []
    for d in raw_directions:
        tangent = d - (d * axis).sum(-1, keepdim=True) * axis
        scale = torch.linalg.vector_norm(tangent, dim=-1, keepdim=True)
        directions.append(tangent / scale.clamp_min(1e-8))
        norms.append(scale)
    okay = (radius > 1e-8) & (norms[0] > 1e-8) & (norms[1] > 1e-8)
    return k, radius, axis, okay, dict(zip(('shape', 'random'), directions, strict=True))


def path(a, k, radius, okay, d):
    return torch.where(okay, cos(a) * k + sin(a) * radius * d, k)


def endpoints(raw, anchor, noise, coordinates, theta, original, lock):
    k, radius, axis, okay, directions = coordinates
    bf, stats = edits(raw, anchor, noise, theta)
    key_limits(stats, original['limits'])
    pairs = {}
    fp_error = {'max_relative_norm': 0., 'max_radians': 0.}
    for name, d in directions.items():
        pair = tuple(path(sign * theta, k, radius, okay, d) for sign in (1, -1))
        old = (bf[f'{name}/plus'], bf[f'{name}/minus'])
        for f, b in zip(pair, old, strict=True):
            need(raw_equal(f.to(anchor.dtype), b), 'Unrounded endpoints fail the original BF16 coordinate replay')
            n = torch.linalg.vector_norm(f, dim=-1, keepdim=True)
            ax = (f / n.clamp_min(1e-8) * axis).sum(-1, keepdim=True)
            pr = torch.linalg.vector_norm(f / n.clamp_min(1e-8) - ax * axis, dim=-1, keepdim=True)
            fp_error['max_relative_norm'] = max(fp_error['max_relative_norm'],
                float(((n - radius).abs() / radius.clamp_min(1e-8))[okay].max()))
            fp_error['max_radians'] = max(fp_error['max_radians'],
                float((torch.atan2(pr, ax)[okay] - theta).abs().max()))
        cast = tuple(b.float() for b in old)
        displacement = torch.cat([(f - k).flatten() for f in pair])
        error = torch.cat([(b - f).flatten() for b, f in zip(cast, pair, strict=True)])
        pairs[name] = (old, cast, pair, relative_rms(error, displacement))
    need(fp_error['max_relative_norm'] <= lock['tolerance']['max_fp32_norm_error'] and
         fp_error['max_radians'] <= lock['tolerance']['max_fp32_radians_error'], 'FP32 angle or radius cap missed')
    return pairs, {'bf16': stats, 'fp32': fp_error}


def mean(x):
    return float(x.double().mean())


def centered(x):
    v = x.double()
    return v - v.mean(-1, keepdim=True)


def relative_rms(error, reference):
    e, r = mean(error.double().square()), mean(reference.double().square())
    return (e / max(r, 1e-30)) ** .5


def exact_fisher(logits, jacobian, gold):
    p = log_softmax(logits.double(), dim=-1).exp()
    h = centered(jacobian)
    c = h - (p * h).sum(-1, keepdim=True)
    derivative = -c.gather(-1, gold[..., None]).squeeze(-1)
    return (p * c.square()).sum(-1), derivative


def nll(logits, gold):
    return -log_softmax(logits.double(), -1).gather(-1, gold[..., None]).squeeze(-1)


def finite_metrics(baseline, plus, minus, gold, theta):
    result = {k: mean(v) for k, v in predict(baseline, plus, minus, gold, theta).items()}
    p = log_softmax(baseline.double(), dim=-1).exp()

    def vari(v):
        d = centered(v)
        return mean((p * (d - (p * d).sum(-1, keepdim=True)).square()).sum(-1))

    da, db = [(signed.double() - baseline.double()) / theta for signed in (plus, minus)]
    even = vari((da + db) / 2)
    quadratic = (vari(da) + vari(db)) / 2
    need(abs(quadratic - result['predictive_fisher'] - even) <= 1e-10 * max(1., quadratic),
         'Odd/even predictive covariance decomposition drift')
    return {**result, 'even_centered_fisher_over_theta2': even,
            'symmetric_kl_higher_than_quadratic_remainder': result['curvature_2kl_over_theta2'] - quadratic}


def drift(reference, other, gold):
    a = log_softmax(reference.double(), -1)
    b = log_softmax(other.double(), -1)
    return {'mean_kl': mean((a.exp() * (a - b)).sum(-1)),
            'other_minus_reference_nll': mean(nll(other, gold) - nll(reference, gold)),
            'centered_logit_rms': mean(centered(other.double() - reference.double()).square()) ** .5}


def check_accuracy(observed, reference, lock):
    lim = lock['tolerance']
    coarse, half = observed
    relscale = abs(coarse - half) / max(coarse, half, 1e-30)
    if reference < lim['min_reference_fisher']:
        return {'within_tolerance': None, 'relative_error': None, 'scale_change': relscale}
    err = [abs(x - reference) / reference for x in observed]
    return {'within_tolerance': max(*err, relscale) <= lim['relative_fisher_error'],
            'relative_error': err, 'scale_change': relscale}


def mechanism(accuracy):
    native_ok, rounded_ok, clean_ok = (a['within_tolerance'] for a in accuracy)
    if clean_ok is None:
        return 'unresolved_low_JVP_Fisher'
    if not clean_ok:
        return 'FP32_reference_finite_angle_departure'
    if not rounded_ok:
        return 'endpoint_rounding_sufficient_for_FP32_departure'
    if not native_ok:
        return 'native_stack_or_operating_point_departure'
    return 'all_lanes_locally_accurate'


def baseline_controls(net, x, pos):
    raw, _ = native(net, x, pos)
    n0, native_qkv = native(net, x, pos, capture=True)
    raw_key, native_q, native_k, native_v = native_qkv
    same, _ = native(net, x, pos, lambda qkv: (qkv[0], native_k, qkv[2]))
    need(raw_equal(raw, n0) and raw_equal(raw, same), 'Native layer-zero no-op changed bits')
    base = tuple(t.float() for t in (native_q, native_k, native_v))
    with torch.no_grad():
        math_ordinary = math_scores(net, x, pos)
        fp0 = math_scores(net, x, pos, base, base[1])
        fp_repeat = math_scores(net, x, pos, base, base[1].clone())
    need(raw_equal(fp0, fp_repeat) and bool(torch.isfinite(fp0).all()), 'Patched FP32 base did not replay')
    return n0, raw_key, native_k, base, fp0, math_ordinary


def score_panel(net, x, y, pos, noise, original, lock):
    n0, raw, anchor, base, fp0, math_ordinary = baseline_controls(net, x, pos)
    gold = y[:, pos]
    result = {'baseline_nll': {'native_bf16_flash': mean(nll(n0, gold)),
                              'widened_reference_fp32_math': mean(nll(fp0, gold)),
                              'unpatched_fp32_math': mean(nll(math_ordinary, gold))},
              'baseline_drift': {'native_to_widened': drift(n0, fp0, gold),
                                 'native_to_unpatched': drift(n0, math_ordinary, gold),
                                 'unpatched_to_widened': drift(math_ordinary, fp0, gold)},
              'directions': {}, 'coordinate_checks': {}}
    coordinates = angular_coordinates(raw, anchor, noise)
    k, radius, _, okay, directions = coordinates
    for d, unit in directions.items():
        tangent = torch.where(okay, radius * unit, torch.zeros_like(unit))
        with torch.no_grad():
            primal, jac = torch.func.jvp(lambda at: math_scores(net, x, pos, base, at), (k,), (tangent,))
        need(torch.allclose(primal, fp0, rtol=lock['generated_primal_rtol'], atol=lock['generated_primal_atol']) and
             bool(torch.isfinite(jac).all()), 'Forward-mode patch primal or tangent is invalid')
        fisher, derivative = exact_fisher(primal, jac, gold)
        result['directions'][d] = {'exact_fp32_jvp_fisher': mean(fisher),
                                   'exact_fp32_jvp_nll_derivative': mean(derivative), 'radii': []}
    for theta in lock['radii']:
        pairs, geometry = endpoints(raw, anchor, noise, coordinates, theta, original, lock)
        result['coordinate_checks'][str(theta)] = geometry
        for d, (old, cast, pair, key_error) in pairs.items():
            a, b = [native(net, x, pos, lambda qkv: (qkv[0], at, qkv[2]))[0] for at in old]
            with torch.no_grad():
                c, e = [math_scores(net, x, pos, base, at) for at in cast]
                f, g = [math_scores(net, x, pos, base, at) for at in pair]
            lanes = ((n0, a, b), (fp0, c, e), (fp0, f, g))
            values = {name: finite_metrics(baseline, plus, minus, gold, theta)
                      for name, (baseline, plus, minus) in zip(lock['lanes'], lanes, strict=True)}
            dx, dy, dz = [centered((p.double() - m.double()) / (2 * theta)) for _, p, m in lanes]
            result['directions'][d]['radii'].append({'theta': theta, 'lanes': values,
                'rounding_key_displacement_relative_rms': key_error,
                'rounding_logit_secant_relative_rms_vs_unrounded': relative_rms(dy - dz, dz),
                'native_logit_secant_relative_rms_vs_rounded_fp32': relative_rms(dx - dy, dy)})
    for r in result['directions'].values():
        r['accuracy'] = {}
        for metric in ('predictive_fisher', 'curvature_2kl_over_theta2'):
            acc = [check_accuracy([item['lanes'][lane][metric] for item in r['radii']],
                                  r['exact_fp32_jvp_fisher'], lock) for lane in lock['lanes']]
            r['accuracy'][metric] = {'by_lane': dict(zip(lock['lanes'], acc, strict=True)),
                                     'classification': mechanism(acc)}
    end, _ = native(net, x, pos)
    need(raw_equal(n0, end), 'Native computation changed after mixed-precision interventions')
    return result


def derivative_controls(net, x, pos, noise, lock):
    native_logits, raw, anchor, base, fp0, _ = baseline_controls(net, x, pos)
    k, radius, _, okay, ds = angular_coordinates(raw, anchor, noise)
    rhs = lock['generated_fd_angle']
    out = {}
    for name, unit in ds.items():
        direction = torch.where(okay, radius * unit, torch.zeros_like(unit))

        def patched(operand):
            return math_scores(net, x, pos, base, operand)

        with torch.no_grad():
            primal, jac = torch.func.jvp(patched, (k,), (direction,))
            p, m = [patched(path(sign * rhs, k, radius, okay, unit)) for sign in (1, -1)]
        relative = relative_rms(centered((p.double() - m.double()) / (2 * rhs)) - centered(jac), centered(jac))
        need(torch.allclose(primal, fp0, atol=lock['generated_primal_atol'], rtol=lock['generated_primal_rtol']) and
             relative <= lock['generated_fd_relative_rmse_max'], 'Generated forward mode disagrees with a fresh centered finite difference')

        # Compare an independent reverse autodiff computation over a nonzero
        # centered cotangent. Its scale is irrelevant to the adjoint identity.
        cotangent = centered(jac).float()
        with torch.enable_grad():
            leaf = k.detach().requires_grad_(True)
            reverse, = torch.autograd.grad((patched(leaf) * cotangent).sum(), leaf)
        forward_pair = float((jac.double() * cotangent.double()).sum())
        reverse_pair = float((reverse.double() * direction.double()).sum())
        adjoint = abs(forward_pair - reverse_pair) / max(abs(forward_pair), 1e-30)
        need(forward_pair > 1e-8 and adjoint <= lock['generated_adjoint_relative_error_max'],
             'Generated forward and reverse projection derivatives disagree')
        out[name] = {'centered_small_angle_vs_jvp_relative_rms': relative,
                     'reverse_adjoint_relative_error': adjoint,
                     'positive_centered_jvp_energy': True}

    earlier = pos[pos < x.shape[-1] // 2]
    split = x.shape[-1] // 2
    edited = k.clone()
    edited[:, :, split:] *= -1
    need(len(earlier) and bool((edited != k).any()), 'Generated future mutation is empty')
    with torch.no_grad():
        baseline = math_scores(net, x, earlier, base, k)
        future_math = math_scores(net, x, earlier, base, edited)
    baseline_native, _ = native(net, x, earlier)
    future_native, _ = native(net, x, earlier, lambda qkv: (qkv[0], edited.to(anchor.dtype), qkv[2]))
    need(raw_equal(baseline, future_math) and raw_equal(baseline_native, future_native), 'Future keys leaked into earlier queries')
    if x.is_cuda:
        with sdpa_kernel(SDPBackend.FLASH_ATTENTION):
            old_logits, _ = e257_forward(net, x, pos, 'no-op')
            old_key = edits(raw, anchor, noise, lock['radii'][0])[0]['shape/plus']
            old_plus, _ = e257_forward(net, x, pos, old_key)
        new_plus, _ = native(net, x, pos, lambda qkv: (qkv[0], old_key, qkv[2]))
        need(raw_equal(old_logits, native_logits) and raw_equal(old_plus, new_plus),
             'Generated original E257 executable differs from the E262 BF16 lane')
    return {'directions': out, 'future_key_mutation_exactly_isolated_in_both_backends': True,
            'exact_original_executable_noop_and_shape_plus': True if x.is_cuda else None}
