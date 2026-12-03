"""Pure aggregate scoring for the frozen E707 post-OV response experiment."""

from __future__ import annotations

import numpy as np

from metrics_e707 import response_for_directions, strongest_summary, summarize_cell
from response_e707 import family_draws, target_margins


STUDY = "kam-e707-suffix-write-response-v1"
SEEDS = (791513, 791543, 791553)
FAMILIES = 128
DIRECTIONS = ("radial", "projected_gradient") + tuple(f"probe_{j}" for j in range(8))
ARMS = ("refit", "native") + tuple(f"{d}_{sign}" for d in DIRECTIONS for sign in ("minus", "plus"))
SIGNED_ARMS = tuple((2+2*j, 3+2*j) for j in range(len(DIRECTIONS)))
DRAWS = 20_000
BOOTSTRAP_SEED = 707119
GEOMETRY_FLOOR = 48
DOSE_RELATIVE_TOL = .01
PRACTICAL = .10
PRIMARY = ("radial_odd", "gradient_odd", "gradient_minus_radial_odd")
QUANTILES = (1/120, 119/120)
DIAGNOSTIC_FLAGS = (
    "source_locked", "all_three_radial_checkpoints_authenticated", "fixed_first_block_sites_checked",
    "original_eager_fp32_b16", "same_refit_recipient_checked", "native_noop_bitwise",
    "radial_plus_native_parity_checked", "label_free_base_geometry_audited",
    "gradient_uses_owner_local_target", "projected_gradient_and_probe_basis_checked",
    "realized_post_ov_dose_and_sign_geometry_audited",
)
DIAGNOSTICS = {
    "study": STUDY, "status": "complete-physical-scope",
    **dict.fromkeys(DIAGNOSTIC_FLAGS, True),
}


def _hold(reason):
    return {"study": STUDY, "status": "hold", "decision": "hold", "reason": reason, "aggregate_only": True}


def _same_contract(card):
    return (type(card) is dict and set(card) == set(DIAGNOSTICS)
            and type(card["study"]) is str and card["study"] == STUDY
            and type(card["status"]) is str and card["status"] == DIAGNOSTICS["status"]
            and all(card[name] is True for name in DIAGNOSTIC_FLAGS))


def _counts(mask):
    return {str(seed): int(mask[i].sum()) for i, seed in enumerate(SEEDS)}


def _is_array(x, shape, dtype):
    return x.shape == shape and x.dtype == np.dtype(dtype)


def _two_world(mask):
    return mask.all(axis=-1)


def _intervals(effects, families):
    if not families.any(axis=1).all():
        return None, {"status": "empty_eligible_seed", "draws_completed": 0}
    rng = np.random.Generator(np.random.PCG64(BOOTSTRAP_SEED))
    weights = rng.multinomial(FAMILIES, np.full(FAMILIES, 1/FAMILIES), size=DRAWS)
    draw, failed = family_draws(effects, families, weights)
    if draw is None:
        return None, {"status": "zero_matched_denominator", "draws_completed": 0,
                      "zero_denominator_draws": int(failed.any(axis=1).sum()),
                      "zero_denominator_draws_by_seed": _counts(failed.T)}
    return np.quantile(draw, QUANTILES, method="inverted_cdf", axis=0).T.tolist(), {
        "status": "complete", "draws_completed": DRAWS,
    }


def _decision(intervals, families):
    if np.any(families.sum(axis=1) < GEOMETRY_FLOOR) or intervals is None:
        return {"verdict": "hold", "headroom_supported": None, "radial_odd_equivalent_small": None}
    radial, grad, gain = intervals
    headroom = grad[0] > PRACTICAL and gain[0] > PRACTICAL
    radial_small = radial[0] > -PRACTICAL and radial[1] < PRACTICAL
    if headroom:
        verdict = "supported"
    elif grad[1] < PRACTICAL or gain[1] < PRACTICAL:
        verdict = "practical_headroom_excluded"
    else:
        verdict = "unresolved"
    return {"verdict": verdict, "headroom_supported": headroom, "radial_odd_equivalent_small": radial_small}


def _per_direction(components, controls, families):
    report = {}
    for j, name in enumerate(DIRECTIONS):
        scope = families & _two_world(controls[:,j])
        report[name] = {
            "families_by_seed": _counts(scope),
            **{component: summarize_cell(values[:,j].mean(axis=-1), scope)
               for component, values in components.items()},
        }
    return report


def _probe_rms(components, valid, families):
    all_probe = families & np.all(_two_world(valid[:,2:]), axis=1)
    family_probe_norm = np.mean(np.sqrt(np.mean(np.square(components["odd"][:,2:]), axis=1)), axis=-1)
    return {"all_eight_valid_families_by_seed": _counts(all_probe),
            "mean_within_world_probe_odd_rms": summarize_cell(family_probe_norm, all_probe)}


def _bitwise_rows(left, right):
    return np.all(np.ascontiguousarray(left).view("<u4") ==
                  np.ascontiguousarray(right).view("<u4"), axis=-1)


def _fallback_contract(logits, norms, direction_ok, gradient_exists):
    radial_failed = ~direction_ok[:,0]
    radial_minus = SIGNED_ARMS[0][0]
    if (np.any(norms[:,0,:,:,0][radial_failed] != 0)
            or not np.all(_bitwise_rows(logits[:,radial_minus][radial_failed], logits[:,0][radial_failed]))):
        return False
    if np.any(direction_ok[:,1] & ~gradient_exists):
        return False
    for j, (minus, plus) in enumerate(SIGNED_ARMS[1:], start=1):
        inactive = ~direction_ok[:,j]
        if np.any(norms[:,j][inactive] != 0):
            return False
        if not np.all(_bitwise_rows(logits[:,minus][inactive], logits[:,0][inactive])):
            return False
        if not np.all(_bitwise_rows(logits[:,plus][inactive], logits[:,0][inactive])):
            return False
    return True


def summarize(targets, logits, geometry_ok, diagnostics, *, realized_post_ov_norm, runner_up,
              gradient_valid, direction_ok):
    """Accumulate only approved scalar reports after external artifact authentication."""
    if not _same_contract(diagnostics):
        return _hold("unverified_physical_scope")
    try:
        targets, logits, geometry_ok, norms, rival, gradient, valid = map(
            np.asarray, (targets, logits, geometry_ok, realized_post_ov_norm,
                         runner_up, gradient_valid, direction_ok))
    except (TypeError, ValueError):
        return _hold("exact_array_contract")
    shape = (len(SEEDS), FAMILIES, 2)
    signed = (len(SEEDS), len(DIRECTIONS), FAMILIES, 2)
    if not all((
        _is_array(targets, (FAMILIES,2,2), "<i8"),
        _is_array(logits, (len(SEEDS),len(ARMS),FAMILIES,2,192), "<f4"),
        _is_array(geometry_ok, shape, "bool"),
        _is_array(norms, (*signed,2), "<f8"),
        _is_array(rival, shape, "<i8"),
        _is_array(gradient, shape, "bool"),
        _is_array(valid, signed, "bool"),
    )):
        return _hold("exact_array_contract")
    if not np.isfinite(logits).all() or not np.isfinite(norms).all() or np.any(norms < 0):
        return _hold("nonfinite_or_negative_physical_input")
    if (np.any(targets < 0) or np.any(targets[...,0] >= 64) or np.any(targets[...,1] >= 128)
            or not np.array_equal(targets[:,0,0], targets[:,1,0])
            or not np.array_equal((targets[:,0,1]+71)%128, targets[:,1,1])
            or np.any(rival < 0) or np.any(rival >= 128) or np.any(rival == targets[...,1])):
        return _hold("paired_native_target_or_competitor_contract")
    if not _bitwise_rows(logits[:,1], logits[:,SIGNED_ARMS[0][1]]).all():
        return _hold("radial_positive_stock_logit_parity")
    if not _fallback_contract(logits, norms, valid, gradient):
        return _hold("invalid_direction_must_reuse_exact_refit")

    smooth, strongest, actual_rival = target_margins(logits[...,64:], targets[...,1], rival[:,None])
    if not np.array_equal(actual_rival[:,0], rival) or not np.array_equal(smooth[:,0], strongest[:,0]):
        return _hold("exact_fixed_refit_rival_ordinal")

    rho = norms[:,0,:,:,1]
    dose_valid = (rho > 0)[:,None] & np.all(
        (norms > 0) & (np.abs(norms - rho[:,None,:,:,None]) <= DOSE_RELATIVE_TOL*rho[:,None,:,:,None]),
        axis=-1)
    signed_valid = valid & dose_valid
    radial_control = geometry_ok & signed_valid[:,0]
    primary_view = radial_control & gradient & signed_valid[:,1]
    primary_family = _two_world(primary_view)
    radial_family = _two_world(radial_control)
    all_families = np.ones((len(SEEDS),FAMILIES), dtype=bool)
    smooth_terms = response_for_directions(smooth, SIGNED_ARMS)
    strongest_terms = response_for_directions(strongest, SIGNED_ARMS)
    r, g = smooth_terms["odd"][:,0], smooth_terms["odd"][:,1]
    held_effect = np.stack((r.mean(axis=-1), g.mean(axis=-1), (g-r).mean(axis=-1)), axis=-1)
    bounds, inference = _intervals(held_effect, primary_family)
    decision = _decision(bounds, primary_family)
    contrasts = {
        name: {**summarize_cell(held_effect[...,j], primary_family),
               "interval": None if bounds is None else bounds[j]}
        for j, name in enumerate(PRIMARY)
    }
    return {
        "study": STUDY, "status": "complete-aggregates", "decision": decision, "aggregate_only": True,
        "scope": "fixed-sites-three-checkpoint-label-assisted-directional-diagnostic",
        "seed_order": list(SEEDS),
        "primary_fixed_rival_odd_contrasts": contrasts,
        "geometry": {
            "total_families_per_seed": FAMILIES,
            "primary_both_world_floor_per_seed": GEOMETRY_FLOOR,
            "label_free_base_views_by_seed": _counts(geometry_ok),
            "label_free_base_both_world_families_by_seed": _counts(_two_world(geometry_ok)),
            "physically_matched_radial_both_world_families_by_seed": _counts(radial_family),
            "projected_gradient_defined_views_by_seed": _counts(gradient),
            "projected_gradient_defined_both_world_families_by_seed": _counts(_two_world(gradient)),
            "label_free_base_and_defined_gradient_views_by_seed": _counts(geometry_ok & gradient),
            "label_free_base_and_defined_gradient_both_world_families_by_seed": _counts(
                _two_world(geometry_ok & gradient)),
            "matched_radial_with_undefined_gradient_views_by_seed": _counts(
                radial_control & ~gradient),
            "radial_and_defined_gradient_with_failed_gradient_render_views_by_seed": _counts(
                radial_control & gradient & ~signed_valid[:,1]),
            "zero_or_unavailable_projected_gradient_among_base_views_by_seed": _counts(geometry_ok & ~gradient),
            "primary_matched_both_world_families_by_seed": _counts(primary_family),
            "directions_with_valid_signed_realization_views_by_seed": {
                name: _counts(signed_valid[:,j]) for j, name in enumerate(DIRECTIONS)},
        },
        "inference": {
            "draws": DRAWS, "seed": BOOTSTRAP_SEED, "quantiles": list(QUANTILES),
            "full_roster_shared_family_resampling": True, "seed_specific_valid_denominators": True,
            "practical_floor_logits": PRACTICAL, **inference,
        },
        "fixed_rival_finite_response": _per_direction(smooth_terms, signed_valid, primary_family),
        "strongest_rival_finite_response": _per_direction(strongest_terms, signed_valid, primary_family),
        "label_free_radial_population_response": {
            "fixed_rival_odd": summarize_cell(smooth_terms["odd"][:,0].mean(axis=-1), radial_family),
            "fixed_rival_even": summarize_cell(smooth_terms["even"][:,0].mean(axis=-1), radial_family),
        },
        "fixed_nonadaptive_probe_panel": _probe_rms(smooth_terms, signed_valid, primary_family),
        "registered_exact_refit_fallback": {
            "radial_minus_when_radial_pair_invalid": True, "never_replaces_radial_plus": True,
            "both_signs_when_gradient_or_probe_pair_invalid": True,
        },
        "all_roster_payload_competence": strongest_summary(strongest, actual_rival, rival, all_families, SEEDS, ARMS),
        "primary_population_payload_competence": strongest_summary(
            strongest, actual_rival, rival, primary_family, SEEDS, ARMS),
    }
