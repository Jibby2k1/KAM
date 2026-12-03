"""Pure E697 owner arithmetic. This module neither loads nor writes artifacts."""
from __future__ import annotations

import numpy as np

STUDY = "kam-e697-trained-radial-write-v1"
SEEDS = (791513, 791543, 791553)
GEOMETRIES = ("radial", "dot")
ARMS = ("native", "no_energy", "refit", "sham", "lifted")
DIAGNOSTIC_FLAGS = (
    "source_locked", "all_three_pair_files_authenticated", "original_eager_fp32_b16",
    "native_noop_bitwise", "lifted_probability_and_write_parity_checked",
    "sham_realized_norm_checked", "geometry_ok_audited",
)
DIAGNOSTICS = {
    "study": STUDY, "status": "complete-physical-scope",
    **dict.fromkeys(DIAGNOSTIC_FLAGS, True),
}
FAMILIES = 128
STOCK_FLOOR = 103
GEOMETRY_FLOOR = 96
PRACTICAL_FLOOR = 0.10
LIFTED_LOGIT_TOLERANCE = 2e-4
DRAWS = 20_000
FIXED_SEED = 697091
CROSSED_SEED = 697093


def _hold(reason, extra=None):
    return {
        "study": STUDY, "status": "hold", "reason": reason,
        **({} if extra is None else extra),
    }


def _scope_matches(diagnostics):
    return (
        isinstance(diagnostics, dict) and set(diagnostics) == set(DIAGNOSTICS)
        and type(diagnostics["study"]) is str and diagnostics["study"] == STUDY
        and type(diagnostics["status"]) is str and diagnostics["status"] == DIAGNOSTICS["status"]
        and all(diagnostics[key] is True for key in DIAGNOSTIC_FLAGS)
    )


def _complete_head(values, targets):
    indices = np.broadcast_to(targets[..., None], (*values.shape[:-1], 1))
    target = np.take_along_axis(values, indices, axis=-1)[..., 0]
    masked = values.copy()
    np.put_along_axis(masked, indices, -np.inf, axis=-1)
    strongest = masked.max(axis=-1)
    winners = values.argmax(axis=-1)
    top = values.max(axis=-1, keepdims=True)
    ties = np.sum(values == top, axis=-1) > 1
    return {"margin": target.astype(np.float64) - strongest.astype(np.float64),
            "stable": winners == targets, "top_tie": ties}


def _mirrored_margin(values, targets):
    own = np.broadcast_to(targets[..., None], (*values.shape[:-1], 1))
    rival = np.broadcast_to(targets[..., ::-1, None], (*values.shape[:-1], 1))
    return (np.take_along_axis(values, own, axis=-1)[..., 0].astype(np.float64)
            - np.take_along_axis(values, rival, axis=-1)[..., 0].astype(np.float64))


def _aggregate(entity, payload, mirrored, selection):
    es = entity["margin"][selection] > 0
    ps = payload["margin"][selection] > 0
    ef = entity["stable"][selection]
    pf = payload["stable"][selection]
    contrast = mirrored[selection]
    selected_families = int(np.count_nonzero(selection))
    return {
        "families": selected_families,
        "views": selected_families * 2,
        "entity_strict_views": int(es.sum()),
        "payload_strict_views": int(ps.sum()),
        "joint_strict_views": int((es & ps).sum()),
        "paired_full_payload_strict_families": int(ps.all(axis=-1).sum()),
        "paired_joint_strict_families": int((es & ps).all(axis=-1).sum()),
        "entity_stable_views": int(ef.sum()),
        "payload_stable_views": int(pf.sum()),
        "paired_full_payload_stable_following_families": int(pf.all(axis=-1).sum()),
        "paired_joint_stable_families": int((ef & pf).all(axis=-1).sum()),
        "paired_two_world_code_strict_following_families": int((contrast > 0).all(axis=-1).sum()),
        "entity_top_tie_views": int(entity["top_tie"][selection].sum()),
        "payload_top_tie_views": int(payload["top_tie"][selection].sum()),
        "mean_entity_margin": float(entity["margin"][selection].mean()) if selected_families else None,
        "mean_full_payload_margin": float(payload["margin"][selection].mean()) if selected_families else None,
        "mean_two_world_code_margin": float(contrast.mean()) if selected_families else None,
    }


def _pair_bounds(arr):
    lo, hi = np.quantile(arr, (0.0125, 0.9875), method="inverted_cdf")
    return [float(lo), float(hi)]


def _intervals(effects, used):
    indices = np.flatnonzero(used)
    if not len(indices):
        return None
    retained = effects[:, indices, :]
    size = len(indices)
    rng = np.random.Generator(np.random.PCG64(FIXED_SEED))
    sample_family = rng.integers(size, size=(DRAWS, size))
    average = retained.mean(axis=0)
    conditional = [average[sample_family, arm].mean(axis=1) for arm in range(2)]
    replay = np.random.Generator(np.random.PCG64(CROSSED_SEED))
    crossed_family = replay.integers(size, size=(DRAWS, size))
    crossed_seed = replay.integers(len(SEEDS), size=(DRAWS, len(SEEDS)))
    crossed = [
        retained[crossed_seed[:, :, None], crossed_family[:, None, :], arm].mean(axis=(1, 2))
        for arm in range(2)
    ]
    return [{
        "mean": float(average[:, arm].mean()),
        "per_seed_means": [float(v) for v in retained[:, :, arm].mean(axis=1)],
        "simultaneous_95_family_interval_fixed_seeds": _pair_bounds(conditional[arm]),
        "crossed_seed_family_interval_exploratory": _pair_bounds(crossed[arm]),
    } for arm in range(2)]


def summarize(targets, logits, geometry_ok, diagnostics):
    """Consume sealed held values and return only the predeclared aggregate schema.

    All three arguments are numeric arrays. Caller provides already authenticated
    scope flags after the model artifact is sealed and before reading the target key.
    """
    if not _scope_matches(diagnostics):
        return _hold("unverified_physical_scope")
    try:
        targets, logits, geometry_ok = map(np.asarray, (targets, logits, geometry_ok))
    except (TypeError, ValueError):
        return _hold("exact_array_contract")
    if (targets.shape != (FAMILIES, 2, 2) or targets.dtype != np.dtype("<i8")
            or logits.shape != (3, 2, 5, FAMILIES, 2, 192) or logits.dtype != np.dtype("<f4")
            or geometry_ok.shape != (3, FAMILIES, 2) or geometry_ok.dtype != np.dtype("bool")):
        return _hold("exact_array_contract")
    if not np.isfinite(logits).all():
        return _hold("nonfinite_full_logits")
    if (np.any(targets < 0) or np.any(targets[..., 0] >= 64) or np.any(targets[..., 1] >= 128)
            or not np.array_equal(targets[:, 0, 0], targets[:, 1, 0])
            or not np.array_equal((targets[:, 0, 1] + 71) % 128, targets[:, 1, 1])):
        return _hold("paired_native_target_contract")

    native = logits[:, :, 0]
    lifted = logits[:, :, 4]
    lift_delta = np.abs(native.astype(np.float64) - lifted.astype(np.float64)).max(axis=-1)
    lift_bits = np.all(np.ascontiguousarray(native).view(np.uint32) ==
                       np.ascontiguousarray(lifted).view(np.uint32), axis=-1)
    lift_report = {
        name: {
            "maximum_full_logit_error": float(lift_delta[:, kind].max()),
            "bitwise_exact_full_logit_views": int(lift_bits[:, kind].sum()),
            "views": len(SEEDS) * FAMILIES * 2,
        }
        for kind, name in enumerate(GEOMETRIES)
    }
    if np.any(lift_delta > LIFTED_LOGIT_TOLERANCE):
        return _hold("lifted_full_logit_tolerance", {"lifted_check": lift_report})

    entity = _complete_head(logits[..., :64], targets[..., 0])
    payload = _complete_head(logits[..., 64:], targets[..., 1])
    mirrored = _mirrored_margin(logits[..., 64:], targets[..., 1])
    joint = (entity["margin"] > 0) & (payload["margin"] > 0)
    per_seed_stock = joint[:, 0, 0].all(axis=-1)
    stock_counts = per_seed_stock.sum(axis=-1)
    all_rows = np.ones(FAMILIES, dtype=bool)
    geometry_pass = geometry_ok.all(axis=-1)
    common = geometry_pass.all(axis=0)
    selected_competent = common & per_seed_stock.all(axis=0)
    metrics = {}
    for seed_index, seed in enumerate(SEEDS):
        views = {
            "all_families": all_rows,
            "common_label_free_geometry": common,
            "own_radial_label_free_geometry": geometry_pass[seed_index],
            "outcome_conditioned_common_geometry_stock_competent": selected_competent,
        }
        by_geometry = {}
        for kind, name in enumerate(GEOMETRIES):
            by_arm = {}
            for arm_index, arm in enumerate(ARMS):
                index = (seed_index, kind, arm_index)
                e = {field: values[index] for field, values in entity.items()}
                p = {field: values[index] for field, values in payload.items()}
                by_arm[arm] = {subset: _aggregate(e, p, mirrored[index], chosen)
                               for subset, chosen in views.items()}
            by_geometry[name] = by_arm
        metrics[str(seed)] = by_geometry

    data = payload["margin"][:, 0].mean(axis=-1)
    original = data[:, 0]
    contrasts = np.stack((original - data[:, 2], original - data[:, 3]), axis=-1)
    interval = _intervals(contrasts, common)
    names = ("D1_native_minus_refit", "D2_native_minus_sham")
    primary = {}
    for a, name in enumerate(names):
        result = {
            "all128_descriptive_mean": float(contrasts[..., a].mean()),
            "common_family_count": int(common.sum()),
            "common_geometry_effect": None if interval is None else interval[a],
            "scope_status": "descriptive_only",
        }
        primary[name] = result

    stock_gate = bool((stock_counts >= STOCK_FLOOR).all())
    geometry_gate = int(common.sum()) >= GEOMETRY_FLOOR
    if stock_gate and geometry_gate:
        for name in names:
            result = primary[name]
            lo, hi = result["common_geometry_effect"]["simultaneous_95_family_interval_fixed_seeds"]
            result["scope_status"] = ("supported_above_practical_floor" if lo > PRACTICAL_FLOOR
                                      else "practical_floor_excluded" if hi < PRACTICAL_FLOOR
                                      else "unresolved_at_practical_floor")
        dispositions = {primary[name]["scope_status"] for name in names}
        decision = ("supported" if dispositions == {"supported_above_practical_floor"}
                    else "practical_effect_excluded" if "practical_floor_excluded" in dispositions
                    else "unresolved")
    else:
        decision = "hold"

    status = "complete-aggregates"
    return {
        "study": STUDY,
        "status": status,
        "decision": decision,
        "conditional_on_three_fixed_model_pairs": True,
        "lifted_check": lift_report,
        "admission": {
            "all_families_per_seed": FAMILIES,
            "strict_stock_both_world_joint_floor_per_seed": STOCK_FLOOR,
            "strict_radial_stock_both_world_joint_families": {
                str(seed): int(stock_counts[i]) for i, seed in enumerate(SEEDS)},
            "stock_gate_passed": stock_gate,
            "predefined_common_geometry_floor": GEOMETRY_FLOOR,
            "common_label_free_geometry_families": int(common.sum()),
            "common_geometry_gate_passed": geometry_gate,
            "label_free_geometry_views_by_seed": {
                str(seed): int(geometry_ok[i].sum()) for i, seed in enumerate(SEEDS)},
            "label_free_geometry_both_world_families_by_seed": {
                str(seed): int(geometry_pass[i].sum()) for i, seed in enumerate(SEEDS)},
            "outcome_conditioned_stock_competent_common_families": int(selected_competent.sum()),
        },
        "practical_floor_logits": PRACTICAL_FLOOR,
        "inference": {"draws": DRAWS, "fixed_family_pcg64_seed": FIXED_SEED,
                      "exploratory_crossed_pcg64_seed": CROSSED_SEED,
                      "each_simultaneous_interval_quantiles": [0.0125, 0.9875]},
        "primary_radial_payload_margin": primary,
        "all_native_head_metrics_by_seed": metrics,
    }
