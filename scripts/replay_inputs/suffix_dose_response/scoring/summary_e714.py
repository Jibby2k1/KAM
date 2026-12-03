"""Aggregate-only scoring for the fixed E714 dose response and its matched panel."""

from __future__ import annotations

import numpy as np

STUDY = "kam-e714-suffix-dose-response-v1"
SEEDS = (791513, 791543, 791553)
FAMILIES = 128
DOSES = (("half", .5), ("one", 1.), ("two", 2.), ("four", 4.))
DIRECTIONS = ("radial", "projected_gradient")
ARMS = ("refit", "native") + tuple(
    f"{direction}_{dose}_{sign}"
    for dose, _ in DOSES for direction in DIRECTIONS for sign in ("minus", "plus")
)
SIGNED = np.arange(2, len(ARMS)).reshape(len(DOSES), len(DIRECTIONS), 2)
NATIVE_PLUS = ARMS.index("radial_one_plus")
DRAWS = 20_000
BOOTSTRAP_SEED = 714119
QUANTILES = (.00625, .99375)
FLOOR = 48
RESPONSE_MARGIN = .10
SCALING_MARGIN = .01
DOSE_TOLERANCE = .01
# A norm of the difference of two finite 64-coordinate FP32 residuals.
MAX_PHYSICAL_NORM = 16. * float(np.finfo(np.float32).max)
PRIMARY = (
    "gradient_four_odd", "gradient_minus_radial_four_odd", "radial_four_odd",
    "gradient_four_over_four_minus_gradient_one_odd",
)
DIAGNOSTICS = {
    "study": STUDY,
    "status": "complete-physical-scope",
    "source_locked": True,
    "all_three_radial_checkpoints_authenticated": True,
    "fixed_first_block_sites_checked": True,
    "original_eager_fp32_b16": True,
    "same_refit_recipient_checked": True,
    "native_noop_bitwise": True,
    "radial_one_plus_native_parity_checked": True,
    "label_free_base_geometry_audited": True,
    "gradient_uses_owner_local_target": True,
    "gradient_reused_across_all_doses_checked": True,
    "realized_post_ov_dose_and_sign_geometry_audited": True,
}


def _held_decision():
    return {
        "verdict": "hold",
        "large_response_supported": None,
        "radial_four_equivalent_small": None,
        "gradient_scaling_equivalent_proportional": None,
    }


def _stop(reason):
    return {"study": STUDY, "status": "hold", "aggregate_only": True,
            "reason": reason, "decision": _held_decision()}


def _attested(card):
    return (type(card) is dict and card.keys() == DIAGNOSTICS.keys()
            and all(
                type(card[name]) is type(expected) and card[name] == expected
                for name, expected in DIAGNOSTICS.items()
            ))


def _counts(mask):
    return {str(seed): int(mask[i].sum()) for i, seed in enumerate(SEEDS)}


def _point(family_values, mask):
    per_seed = [float(values[valid].mean()) if valid.any() else None
                for values, valid in zip(family_values, mask, strict=True)]
    return {
        "equal_seed_mean": float(np.mean(per_seed)) if all(v is not None for v in per_seed) else None,
        "per_seed_mean": per_seed,
    }


def _same_words(left, right, word_dtype):
    return np.array_equal(np.ascontiguousarray(left).view(word_dtype),
                          np.ascontiguousarray(right).view(word_dtype))


def _batch_parity(logits, norms, radius, valid):
    if (not _same_words(logits[:, 1], logits[:, NATIVE_PLUS], "<u4")
            or not _same_words(norms[:, 1, 0, :, :, 1], radius, "<u8")):
        return "radial_one_positive_native_parity"
    for dose, directions in enumerate(SIGNED):
        for direction, arm_pair in enumerate(directions):
            invalid = ~valid[:, dose, direction]
            for sign, arm in enumerate(arm_pair):
                if arm == NATIVE_PLUS:
                    continue
                if (np.ascontiguousarray(norms[:, dose, direction, :, :, sign][invalid]).view("<u8").any()
                        or not _same_words(logits[:, arm][invalid], logits[:, 0][invalid], "<u4")):
                    return "invalid_direction_must_reuse_exact_refit"
    return None


def _checked_doses(norms, radius, valid):
    multiplier = np.array([dose for _, dose in DOSES])[None, :, None, None, None, None]
    with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
        requested = radius[:, None, None, :, :, None] * multiplier
        safe_requested = np.where(requested > 0., requested, 1.)
        relative = np.abs(norms - requested) / safe_requested
    good = ((requested > 0.) & np.isfinite(requested) & (norms > 0.)
            & (relative <= DOSE_TOLERANCE)).all(axis=-1)
    return bool((~valid | good).all()), relative


def _payload_margins(logits, payloads, fixed_rival):
    payload_logits = logits[..., 64:]
    indices = np.broadcast_to(payloads[None, None, :, :, None], (*payload_logits.shape[:-1], 1))
    other = payload_logits.copy()
    np.put_along_axis(other, indices, -np.inf, axis=-1)
    strongest_id = other.argmax(axis=-1)
    target = np.take_along_axis(payload_logits, indices, axis=-1)[..., 0].astype(np.float64)
    rival = np.broadcast_to(fixed_rival[:, None, :, :, None], indices.shape)
    fixed = np.take_along_axis(payload_logits, rival, axis=-1)[..., 0].astype(np.float64)
    return target - fixed, target - other.max(axis=-1).astype(np.float64), strongest_id


def _components(margins):
    minus = margins[:, SIGNED[..., 0]]
    plus = margins[:, SIGNED[..., 1]]
    refit = margins[:, 0, None, None]
    toward, away = plus - refit, minus - refit
    return {
        "odd": (plus - minus) / 2.,
        "even": (toward + away) / 2.,
        "plus_minus_refit": toward,
        "minus_minus_refit": away,
    }


def _primary(terms):
    radial_four = terms["odd"][:, 3, 0]
    gradient_four = terms["odd"][:, 3, 1]
    gradient_one = terms["odd"][:, 1, 1]
    return np.stack((
        gradient_four,
        gradient_four - radial_four,
        radial_four,
        gradient_four / 4. - gradient_one,
    ), axis=-1).mean(axis=-2)


def _intervals(family_effects, mask):
    if np.any(mask.sum(axis=-1) < FLOOR):
        return None, {"status": "insufficient_matched_families", "draws_completed": 0}
    rng = np.random.Generator(np.random.PCG64(BOOTSTRAP_SEED))
    multiplicities = rng.multinomial(FAMILIES, np.full(FAMILIES, 1. / FAMILIES), size=DRAWS)
    sample_sizes = multiplicities @ mask.T.astype(np.int64)
    zero = sample_sizes == 0
    if zero.any():
        return None, {"status": "zero_matched_denominator", "draws_completed": 0,
                      "zero_denominator_draws": int(zero.any(axis=1).sum()),
                      "zero_denominator_draws_by_seed": _counts(zero.T)}
    weighted = np.where(mask[..., None], family_effects, 0.).transpose(1, 0, 2)
    totals = (multiplicities @ weighted.reshape(FAMILIES, -1)).reshape(DRAWS, len(SEEDS), len(PRIMARY))
    sample = (totals / sample_sizes[..., None]).mean(axis=1)
    return np.quantile(sample, QUANTILES, axis=0, method="inverted_cdf").T.tolist(), {
        "status": "complete", "draws_completed": DRAWS,
    }


def _decision(bounds):
    if bounds is None:
        return _held_decision()
    gradient, gain, radial, scaling = bounds
    large = gradient[0] > RESPONSE_MARGIN and gain[0] > RESPONSE_MARGIN
    if large:
        verdict = "supported"
    elif gradient[1] < RESPONSE_MARGIN or gain[1] < RESPONSE_MARGIN:
        verdict = "practical_large_response_excluded"
    else:
        verdict = "unresolved"
    return {
        "verdict": verdict,
        "large_response_supported": large,
        "radial_four_equivalent_small": -RESPONSE_MARGIN < radial[0] <= radial[1] < RESPONSE_MARGIN,
        "gradient_scaling_equivalent_proportional": -SCALING_MARGIN < scaling[0] <= scaling[1] < SCALING_MARGIN,
    }


def _curve(terms, scope):
    cells = {}
    for j, (name, radius_factor) in enumerate(DOSES):
        mask = scope[:, j]
        per_direction = {}
        for i, direction in enumerate(DIRECTIONS):
            per_direction[direction] = {
                name: _point(values[:, j, i].mean(axis=-1), mask)
                for name, values in terms.items()
            }
            per_direction[direction]["odd_over_nominal_radius_factor"] = _point(
                terms["odd"][:, j, i].mean(axis=-1) / radius_factor, mask)
        cells[name] = {
            "nominal_radius_factor": radius_factor, "families_by_seed": _counts(mask),
            **per_direction,
            "gradient_minus_radial_odd": _point(
                (terms["odd"][:, j, 1] - terms["odd"][:, j, 0]).mean(axis=-1), mask),
        }
    return cells


def _competence(margins, current_rival, fixed_rival, scope):
    report = {}
    for arm, name in enumerate(ARMS):
        by_seed = {}
        for i, seed in enumerate(SEEDS):
            mask = scope[i]
            views = margins[i, arm, mask]
            strict = views > 0.
            by_seed[str(seed)] = {
                "families": int(mask.sum()),
                "strict_payload_views": int(strict.sum()),
                "strict_payload_both_world_families": int(strict.all(axis=-1).sum()),
                "mean_strongest_rival_margin": float(views.mean()) if views.size else None,
                "strongest_rival_changed_views": int(
                    (current_rival[i, arm, mask] != fixed_rival[i, mask]).sum()),
            }
        report[name] = by_seed
    return report


def _dose_receipt(relative_errors, valid, radius, norms, gradient):
    return {
        "native_positive_radius_mean_by_seed": {
            str(seed): float(np.mean(radius[i])) for i, seed in enumerate(SEEDS)
        },
        "valid_pair_and_relative_radius_error": {
            name: {
                direction: {
                    "valid_views_by_seed": _counts(valid[:, j, i]),
                    "max_relative_endpoint_error_by_seed": {
                        str(seed): float(errors[mask].max()) if mask.any() else None
                        for seed, errors, mask in zip(
                            SEEDS, relative_errors[:, j, i], valid[:, j, i], strict=True)
                    },
                    "mean_realized_endpoint_norm_by_seed": {
                        str(seed): float(sizes[mask].mean()) if mask.any() else None
                        for seed, sizes, mask in zip(
                            SEEDS, norms[:, j, i], valid[:, j, i], strict=True)
                    },
                }
                for i, direction in enumerate(DIRECTIONS)
            }
            for j, (name, _) in enumerate(DOSES)
        },
        "projected_gradient_defined_views_by_seed": _counts(gradient),
        "projected_gradient_defined_both_world_families_by_seed": _counts(gradient.all(axis=-1)),
    }


def summarize(targets, logits, geometry_ok, diagnostics, *, realized_post_ov_norm,
              native_radial_ov_norm, runner_up, gradient_valid, direction_ok):
    """Score only already authenticated owner-local arrays with fixed packing and sites."""
    if not _attested(diagnostics):
        return _stop("unverified_physical_scope")
    try:
        targets, logits, base, norms, radius, rival, gradient, valid = map(np.asarray, (
            targets, logits, geometry_ok, realized_post_ov_norm, native_radial_ov_norm,
            runner_up, gradient_valid, direction_ok,
        ))
    except (TypeError, ValueError):
        return _stop("exact_array_contract")
    view = (len(SEEDS), FAMILIES, 2)
    pair = (len(SEEDS), len(DOSES), len(DIRECTIONS), FAMILIES, 2)
    expected = (
        (targets, (FAMILIES, 2, 2), "<i8"),
        (logits, (len(SEEDS), len(ARMS), FAMILIES, 2, 192), "<f4"),
        (base, view, "bool"), (norms, (*pair, 2), "<f8"),
        (radius, view, "<f8"), (rival, view, "<i8"), (gradient, view, "bool"),
        (valid, pair, "bool"),
    )
    if any(a.shape != shape or a.dtype != np.dtype(dtype) for a, shape, dtype in expected):
        return _stop("exact_array_contract")
    if (not np.isfinite(logits).all() or not np.isfinite(norms).all()
            or not np.isfinite(radius).all() or (norms < 0.).any() or (radius < 0.).any()):
        return _stop("nonfinite_or_negative_physical_input")
    if (norms > MAX_PHYSICAL_NORM).any() or (radius > MAX_PHYSICAL_NORM).any():
        return _stop("impossible_fp32_residual_norm")
    subject, payload = targets[..., 0], targets[..., 1]
    if ((subject < 0).any() or (subject >= 64).any()
            or (payload < 0).any() or (payload >= 128).any()
            or not np.array_equal(subject[:, 0], subject[:, 1])
            or not np.array_equal((payload[:, 0] + 71) % 128, payload[:, 1])
            or (rival < 0).any() or (rival >= 128).any() or (rival == payload).any()):
        return _stop("paired_native_target_or_competitor_contract")
    if (valid[:, :, 1] & ~gradient[:, None]).any():
        return _stop("undefined_gradient_cannot_be_valid")
    failed = _batch_parity(logits, norms, radius, valid)
    if failed is not None:
        return _stop(failed)
    dose_ok, relative_error = _checked_doses(norms, radius, valid)
    if not dose_ok:
        return _stop("claimed_valid_dose_outside_recomputed_norm_gate")
    smooth, strongest, actual_rival = _payload_margins(logits, payload, rival)
    if not np.array_equal(actual_rival[:, 0], rival):
        return _stop("exact_fixed_refit_rival_ordinal")

    base_gradient = base & gradient
    two_directions = valid.all(axis=2)
    primary_mask = (base_gradient & two_directions[:, 1] & two_directions[:, 3]).all(axis=-1)
    available = primary_mask[:, None] & two_directions.all(axis=-1)
    complete = available.all(axis=1)
    fixed_scope = np.broadcast_to(complete[:, None], available.shape)
    smooth_terms, strongest_terms = _components(smooth), _components(strongest)
    primary = _primary(smooth_terms)
    secondary = _primary(strongest_terms)
    bounds, inference = _intervals(primary, primary_mask)
    return {
        "study": STUDY, "status": "complete-aggregates", "aggregate_only": True,
        "scope": "fixed-sites-three-radial-checkpoints-label-assisted-directional-diagnostic",
        "seed_order": list(SEEDS),
        "decision": _decision(bounds),
        "primary_fixed_rival_odd_contrasts": {
            name: {**_point(primary[..., i], primary_mask), "interval": None if bounds is None else bounds[i]}
            for i, name in enumerate(PRIMARY)
        },
        "secondary_strongest_rival_odd_contrasts": {
            name: _point(secondary[..., i], primary_mask) for i, name in enumerate(PRIMARY)
        },
        "inference": {
            "draws": DRAWS, "seed": BOOTSTRAP_SEED, "quantiles": list(QUANTILES),
            "quantile_method": "inverted_cdf",
            "full_roster_shared_family_resampling": True,
            "seed_specific_valid_denominators": True,
            "practical_floor_logits": RESPONSE_MARGIN,
            "proportionality_margin_logits": SCALING_MARGIN,
            **inference,
        },
        "geometry": {
            "families_per_seed": FAMILIES,
            "primary_both_world_floor_per_seed": FLOOR,
            "label_free_base_views_by_seed": _counts(base),
            "label_free_base_both_world_families_by_seed": _counts(base.all(axis=-1)),
            "base_with_undefined_gradient_views_by_seed": _counts(base & ~gradient),
            "base_with_defined_gradient_both_world_families_by_seed": _counts(base_gradient.all(axis=-1)),
            "primary_matched_both_world_families_by_seed": _counts(primary_mask),
            "all_four_doses_matched_both_world_families_by_seed": _counts(complete),
            **_dose_receipt(relative_error, valid, radius, norms, gradient),
        },
        "dose_curve_primary_population_available_by_dose": {
            "fixed_refit_rival": _curve(smooth_terms, available),
            "recomputed_strongest_rival": _curve(strongest_terms, available),
        },
        "dose_curve_fixed_same_population_all_four_doses": {
            "fixed_refit_rival": _curve(smooth_terms, fixed_scope),
            "recomputed_strongest_rival": _curve(strongest_terms, fixed_scope),
        },
        "all_roster_payload_competence": _competence(
            strongest, actual_rival, rival, np.ones_like(primary_mask)),
        "primary_population_payload_competence": _competence(strongest, actual_rival, rival, primary_mask),
        "fallback_and_physical_parity_independently_rechecked": True,
    }
