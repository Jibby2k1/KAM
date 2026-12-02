"""Float64 population statistics on the fixed, response-free sign census."""

from hashlib import sha256

import numpy as np

from bare_e316 import (
    CENSUS_ROWS, FLIPS, MASKS, PHYSICAL_BATCH_ROWS, SCALAR_COUNT, SIGNS,
    TEACHER, ray, scalar_tuples, sign_character,
)


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


BASIS = np.asarray([[sign_character(s, m) for s in SIGNS] for m in MASKS], dtype=np.float64)
FLIP_ORDER = {
    flip: np.asarray([idx ^ sum(1 << (3 - j) for j in range(4) if flip & (1 << j))
                      for idx in range(16)])
    for flip in FLIPS
}
DEGREE_MASKS = {degree: [m for m in MASKS if m.bit_count() == degree] for degree in range(5)}


def scaled_error(a, b):
    return float(np.max(np.abs(a - b))) / max(1., float(np.max(np.abs(a))), float(np.max(np.abs(b))))


def check_identity(a, b, tol, reason):
    error = scaled_error(np.asarray(a), np.asarray(b))
    require(error <= tol, reason)
    return error


def census(wire):
    """Build and hash an independent vectorized rendition of the rational fixture wire."""
    levels = np.asarray(tuple(scalar_tuples()), dtype=np.int64)
    n = len(levels)
    carriers = np.empty((n, 16, 9), dtype=np.int64)
    carriers[:, :, :4] = SIGNS
    carriers[:, :, 4:8] = (levels + 2)[:, None, :]
    carriers[:, :, 8] = 11
    logical = carriers.reshape(-1, 9)
    pad = logical[:(-len(logical)) % PHYSICAL_BATCH_ROWS]
    physical = np.concatenate((logical, pad))
    integer_sha = lambda z: sha256(np.asarray(z, dtype='<i8', order='C').tobytes()).hexdigest()
    require(n == SCALAR_COUNT and len(logical) == CENSUS_ROWS and
            integer_sha(logical) == wire['logical_sha256_i64le'] and
            integer_sha(physical) == wire['physical_sha256_i64le'] and
            integer_sha(pad) == wire['duplicate_pad_rows_sha256_i64le'] and
            sha256(b'\x01' * len(logical) + b'\x00' * len(pad)).hexdigest() ==
            wire['physical_census_flags_sha256'], 'Frozen bare input wire, order or padding differs')
    coordinates = levels - 4
    squared_radius = (coordinates**2).sum(axis=1)
    groups = {}
    for j, x in enumerate(coordinates.tolist()):
        if squared_radius[j]:
            groups.setdefault(ray(x), []).append(j)
    repeated = [idx for idx in groups.values() if len(idx) > 1]
    require(len(groups) == wire['nonzero_primitive_signed_rays'] and
            len(repeated) == wire['repeated_nonzero_rays'] and
            sum(map(len, repeated)) == wire['repeated_nonzero_ray_tuples'], 'Primitive direction census differs')
    return physical.reshape(-1, PHYSICAL_BATCH_ROWS, 9), coordinates, squared_radius, repeated


def coefficients(h):
    # Nonconstant character sums are zero. Removing one fixed world before
    # their projections makes an exactly cue-constant feature yield exact zero.
    w = (BASIS / 16) @ (h - h[:, :1])
    w[:, 0] = h.mean(axis=1)
    return w


def expected_features(x):
    radius = np.linalg.norm(x, axis=1, keepdims=True)
    a = np.divide(x, radius, out=np.zeros(x.shape, dtype=np.float64), where=radius > 0)
    t = a[:, None, :] * np.repeat(BASIS[list(TEACHER)].T, 2, axis=-1)[None, :, :]
    return a, t


def summary(h, w, centered_scalar, t, want_checks, checks):
    n, _, d = h.shape
    if not n:
        return None
    # Sum Euclidean energy in the original feature units; no row normalization here.
    square = (w**2).sum(axis=2)
    energy = square.mean(axis=0)
    cue = float(np.sum(energy[1:]))
    gold = float(energy[list(TEACHER)].sum())
    dc = w[:, 0]
    cdc = dc - dc.mean(axis=0)
    across_scalar = float((cdc**2).sum(axis=1).mean())
    radius = np.linalg.norm(h, axis=2)
    teacher_energy = float((t**2).sum(axis=2).mean())
    crosses = [w[:, m].T @ centered_scalar[:, offset:offset + 2] / n
               for m, offset in zip(TEACHER, (0, 2), strict=True)]
    cross = np.concatenate(crosses, axis=1)
    cross_norm = float(np.linalg.norm(cross))
    var = cue + across_scalar
    normalizer = (var * teacher_energy)**.5
    result = {
        'tuples': n,
        'balanced_worlds': n * 16,
        'mean_row_norm': float(radius.mean()),
        'rms_row_norm': float(np.sqrt((radius**2).mean())),
        'exact_zero_rows': int(np.count_nonzero(radius == 0)),
        'mask_energy': energy.tolist(),
        'degree_energy': {str(k): float(energy[v].sum()) for k, v in DEGREE_MASKS.items()},
        'within_tuple_cue_energy': cue,
        'teacher_mask_energy': gold,
        'teacher_share_of_cue_energy': None if cue == 0 else gold / cue,
        'teacher_share_of_all_centered_energy': None if var == 0 else gold / var,
        'cue_mean_covariance_trace': across_scalar,
        'teacher_reference_energy': teacher_energy,
        'teacher_cross_covariance_frobenius': cross_norm,
        'teacher_cross_covariance_block_frobenius': [float(np.linalg.norm(g)) for g in crosses],
        'teacher_dimensionless_covariance': None if normalizer == 0 else cross_norm / normalizer,
    }
    if not want_checks:
        return result

    tol = checks['maximum_scaled_moment_identity_error']
    dc_cov = cdc.T @ cdc / n
    other = w[:, 1:].transpose(1, 2, 0)
    mode_cov = other @ other.transpose(0, 2, 1) / n
    total_cov = dc_cov + mode_cov.sum(axis=0)
    h_center = h.reshape(-1, d) - dc.mean(axis=0)
    direct_cov = h_center.T @ h_center / (n * 16)
    direct_cross = h_center.T @ t.reshape(-1, 4) / (n * 16)
    summary_error = {
        'walsh_reconstruction': check_identity(BASIS.T @ w, h, tol, 'FP64 Walsh reconstruction differs'),
        'cue_energy': check_identity((np.square(h - dc[:, None, :]).sum(axis=2)).mean(), cue, tol,
                                     'Parseval cue energy differs'),
        'total_covariance': check_identity(direct_cov, total_cov, tol, 'Direct total covariance differs'),
        'teacher_cross_covariance': check_identity(direct_cross, cross, tol, 'Independent teacher cross-covariance differs'),
    }
    spectral_cutoff = checks['covariance_relative_rank']
    epsilon = checks['psd_scaled_eigenvalue_error_max']
    covariances = np.concatenate((dc_cov[None], mode_cov, total_cov[None]), axis=0)
    spectra = np.linalg.eigvalsh(covariances)
    magnitude = np.maximum(1., np.max(np.abs(spectra), axis=1))[:, None]
    require((spectra >= -epsilon * magnitude).all(), 'Unexpected negative covariance spectrum')
    # Keep small positive eigenvalues, since they may be resolvable relative to an almost-zero matrix.
    spectra = np.maximum(0., spectra)
    cov_summaries = [
        {'trace': float(np.trace(cov)), 'ascending_eigenvalues': ev.tolist(),
         'relative_rank': int(np.count_nonzero(ev > spectral_cutoff * ev[-1]))}
        for cov, ev in zip(covariances, spectra, strict=True)
    ]
    flips = {}
    for mask, order in FLIP_ORDER.items():
        direct = float((np.square(h - h[:, order]).sum(axis=2)).mean())
        by_modes = 4. * sum(energy[m] for m in MASKS if (mask & m).bit_count() % 2)
        difference = check_identity(direct, by_modes, tol, 'Direct sign-flip energy differs')
        flips[str(mask)] = {'direct_mean_squared_change': direct, 'from_walsh_modes': float(by_modes),
                            'scaled_identity_error': difference}

    result.update({
        'covariance_spectra': {'mean_across_tuples': cov_summaries[0], 'cue_modes': {str(m): cov_summaries[m] for m in MASKS[1:]},
                               'total_centered': cov_summaries[-1]},
        'direct_check_errors': summary_error,
        'sign_flip': flips,
    })
    return result


def radial(w, repeated):
    # Uniform over primitive rays, then uniform over raw radii within each ray.
    target = w[:, list(TEACHER)]
    scatter = []
    total = []
    for ids in repeated:
        h = target[ids]
        scatter.append(float(np.square(h - h.mean(axis=0)).sum((1, 2)).mean()))
        total.append(float(np.square(h).sum((1, 2)).mean()))
    s, e = float(np.mean(scatter)), float(np.mean(total))
    return {'repeated_primitive_rays': len(repeated), 'mean_within_ray_teacher_mask_scatter': s,
            'mean_teacher_mask_energy_over_rays': e, 'scatter_fraction': None if e == 0 else s/e}


def feature_report(h, w, scalar, truth, q, repeated, checks):
    require(h.dtype == np.float64 and h.ndim == 3 and h.shape[:2] == w.shape[:2] == (len(q), 16)
            and h.shape == w.shape and np.isfinite(h).all(), 'Expected finite FP64 per-tuple complete worlds')
    result = {
        'all_tuples': summary(h, w, scalar, truth, True, checks),
        'nonzero_tuples': summary(h[q > 0], w[q > 0], scalar[q > 0], truth[q > 0], True, checks),
        'radius_strata': {},
        'radial_positive_scale': radial(w, repeated),
    }
    left = -1
    for hi in checks['scalar_q_inclusive_top']:
        keep = (left < q) & (q <= hi)
        result['radius_strata'][str(hi)] = summary(
            h[keep], w[keep], scalar[keep], truth[keep], False, checks)
        left = hi
    require(sum(r['tuples'] for r in result['radius_strata'].values() if r is not None) == len(q),
            'Radius strata do not partition the census')
    radius = np.linalg.norm(h, axis=2, keepdims=True)
    direction = h / np.maximum(radius, checks['row_unit_norm_divisor_floor'])
    result['row_norm_walsh'] = summary(radius, coefficients(radius), scalar, truth, False, checks)
    result['unit_direction_walsh'] = summary(direction, coefficients(direction), scalar, truth, False, checks)
    return result


def paired(seeds, deltas, primary=None):
    require(len(seeds) == len(deltas) == 5, 'Expected the five original paired seeds')
    by_seed = dict(zip(map(str, seeds), deltas, strict=True))
    if any(v is None for v in deltas):
        return {'by_seed': by_seed, 'mean': None, 'median': None, 'range': None,
                'leave_one_seed_out_range': None, 'positive_seeds': sum(x is not None and x > 0 for x in deltas),
                'negative_seeds': sum(x is not None and x < 0 for x in deltas), 'practical_drop': False if primary else None}
    v = np.asarray(deltas, dtype=np.float64)
    leave_out = (v.sum() - v) / (len(v) - 1)
    result = {'by_seed': by_seed, 'mean': float(v.mean()), 'median': float(np.median(v)),
              'range': [float(v.min()), float(v.max())], 'positive_seeds': int((v > 0).sum()),
              'negative_seeds': int((v < 0).sum()), 'leave_one_seed_out_range':[float(leave_out.min()),float(leave_out.max())]}
    if primary is not None:
        result['practical_drop'] = (
            result['mean'] > primary['mean_adaptive_share_drop_strictly_greater_than'] and
            result['positive_seeds'] >= primary['minimum_positive_paired_seed_count'] and
            result['leave_one_seed_out_range'][0] > 0
        )
    return result


def contrasts(lock, all_views):
    bindings = lock['e290_source_bindings']
    seeds = bindings['paired_seeds']
    k, t = ('K4-adaptive', 'K1-static'), ('T1-adaptive', 'T1-static')
    stage = bindings['terminal_checkpoint_age']
    initial = bindings['initial_checkpoint_age']
    pairs = {'KAM_adaptive_minus_static': (k, (stage, stage)),
             'dot_adaptive_minus_static': (t, (stage, stage)),
             'KAM_minus_dot_adaptive': ((k[0], t[0]), (stage, stage)),
             'KAM_minus_dot_static': ((k[1], t[1]), (stage, stage))}
    pairs.update({f'{arm}_final_minus_family_initial': ((arm, names[1]), (stage, initial))
                  for names in (k, t) for arm in names})
    key = 'teacher_share_of_cue_energy'

    def value(s, arm, age, location):
        return all_views[s, arm, age][location]['all_tuples'][key]

    def difference(left, right):
        return None if left is None or right is None else left - right

    main = {
        arm: paired(seeds, [difference(value(s, arm, stage, 'pre32'), value(s, arm, stage, 'post4'))
                            for s in seeds], lock['primary_post_projection_localization'])
        for arm in (k[0], t[0])
    }
    secondary = {
        name: {
            location: paired(seeds, [difference(value(s, arms[0], ages[0], location),
                                                value(s, arms[1], ages[1], location)) for s in seeds])
            for location in lock['geometry']['head_locations']
        }
        for name, (arms, ages) in pairs.items()
    }
    return {'primary_pre32_minus_post4_target_share': main, 'secondary_same_location_target_share': secondary,
            'uncertainty': 'Finite input census. Five paired seed summaries are descriptive.'}
