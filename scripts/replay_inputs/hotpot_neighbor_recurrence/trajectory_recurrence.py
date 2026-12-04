"""Finite, paired graph recurrence over abstract source-score profiles.

This module accepts prealigned arrays and never opens any measurement, archive,
role or model file. Alignment and byte authentication belong to the caller.
"""

from dataclasses import dataclass

import numpy as np


SEEDS = (731201, 731211, 731221)
ARMS = ("top4-linear", "top4-silu")
AGES = (64, 128, 192, 256)
TRANSITIONS = tuple(zip(AGES, AGES[1:]))
COHORTS = ("linked", "unlinked")
COHORT_SIZE = (68, 70)
PROFILES = 32
SITES = (4, 4)
NEIGHBORS = 8
REFERENCE_DRAWS = 4_096
REFERENCE_SEED = 901269
SUBSAMPLES = 256
SUBSAMPLE_SEED = 901271
SUBSAMPLE_REFERENCE_DRAWS = 256
SUBSAMPLE_REFERENCE_SEED = 901273
MATERIAL_DIFFERENCE = 0.05
MINIMUM_SIGN_NUMERATOR = 9
MINIMUM_SIGN_DENOMINATOR = 10
PROFILE_TOLERANCES = (0.0001, 0.001, 0.005)
RESULT_STUDY = "kam-hotpot-archived-top4-neighbor-recurrence-numerics-v1"


def score_profile(evidence_by_mirror, null_by_mirror):
    """Encode AUC in mirror-major, then layer-major and head-major order."""
    if len(evidence_by_mirror) != 2 or len(null_by_mirror) != 2:
        raise ValueError("exactly two aligned mirrors required")
    profile = []
    for evidence, null in zip(evidence_by_mirror, null_by_mirror, strict=True):
        for scores in (evidence, null):
            if (not isinstance(scores, np.ndarray) or scores.dtype != np.float32
                    or scores.ndim != 3 or scores.shape[1:] != SITES
                    or len(scores) == 0 or not np.isfinite(scores).all()):
                raise ValueError("a nonempty finite FP32 mask-by-layer-by-head array is required")
        wins = np.count_nonzero(evidence[:, None] > null[None, :], axis=(0, 1))
        ties = np.count_nonzero(evidence[:, None] == null[None, :], axis=(0, 1))
        profile.append((2 * wins + ties) / (2 * len(evidence) * len(null)))
    return np.stack(profile).reshape(PROFILES)


def squared_distances(profiles):
    """Direct binary64 squared RMS distances, with no feature scaling or PCA."""
    delta = profiles[:, None, :] - profiles[None, :, :]
    return np.square(delta).sum(axis=-1) / profiles.shape[-1]


@dataclass(frozen=True)
class NeighborGraph:
    weights: np.ndarray
    source: np.ndarray
    target: np.ndarray
    mass: np.ndarray
    kth_radius: np.ndarray
    kth_gap: np.ndarray
    cutoff_tied: np.ndarray
    uniform: bool
    neighbors: int


def neighbor_graph(distances_squared, neighbors=NEIGHBORS):
    """Split the kth-place budget uniformly over exact squared-distance ties."""
    size = len(distances_squared)
    if not 0 < neighbors < size - 1:
        raise ValueError("the kth and (k+1)th neighbors must both exist")
    work = distances_squared.copy()
    np.fill_diagonal(work, np.inf)
    ordered = np.partition(work, (neighbors - 1, neighbors), axis=-1)
    kth = ordered[:, neighbors - 1]
    next_squared = ordered[:, neighbors]
    inner = work < kth[:, None]
    boundary = work == kth[:, None]
    boundary_mass = (neighbors - inner.sum(axis=1)) / boundary.sum(axis=1)
    weights = inner + boundary * boundary_mass[:, None]
    source, target = np.nonzero(weights)
    mass = weights[source, target]
    radius = np.sqrt(kth)
    next_radius = np.sqrt(next_squared)
    # The product form avoids subtraction cancellation for adjacent radii.
    gap = np.divide(next_squared - kth, next_radius + radius,
                    out=np.zeros_like(radius), where=next_radius + radius > 0)
    uniform = bool(len(mass) == size * (size - 1) and np.all(mass == mass[0]))
    return NeighborGraph(weights, source, target, mass, radius, gap, next_squared == kth, uniform, neighbors)


def _reference_maps(strata, size, draws, rng):
    """For each transition, reindex a left graph's vertices into right ones."""
    identity = np.arange(size)
    order = np.broadcast_to(identity, (len(AGES), draws, size)).copy()
    for age in range(1, len(AGES)):
        for indices in strata:
            # NumPy permuted independently shuffles each row along the last axis.
            order[age][:, indices] = rng.permuted(order[age][:, indices], axis=1)
    mappings = []
    for previous, following in zip(order[:-1], order[1:], strict=True):
        forward = np.take_along_axis(following, np.argsort(previous, axis=1), axis=1)
        inverse = np.argsort(forward, axis=1)
        mappings.append((forward, inverse))
    return mappings


def _compare(left, right, mappings):
    size = len(left.weights)
    budget = size * left.neighbors
    if np.array_equal(left.weights, right.weights):
        observed = 1.0
    else:
        observed = min(1.0, float(np.minimum(left.mass, right.weights[left.source, left.target]).sum() / budget))
    if left.uniform or right.uniform:
        # Every off-diagonal edge is identical in the uniform graph. Simultaneously
        # reindexing rows and columns of the other graph leaves overlap unchanged.
        return observed, observed
    forward, inverse = mappings
    if len(right.mass) < len(left.mass):
        left, right = right, left
        forward = inverse
    totals = np.empty(len(forward), dtype=np.float64)
    # Chunking bounds memory independently of draw count, including dense ties.
    batch = max(1, min(64, 262_144 // len(left.mass)))
    for start in range(0, len(forward), batch):
        assignment = forward[start:start + batch]
        matched = right.weights[assignment[:, left.source], assignment[:, left.target]]
        totals[start:start + len(assignment)] = np.minimum(matched, left.mass).sum(axis=1)
    return observed, min(1.0, float(totals.mean() / budget))


def _panel(distances, strata, draws, rng):
    shape = distances.shape[:3]
    graphs = {idx: neighbor_graph(distances[idx]) for idx in np.ndindex(shape)}
    observed = np.empty((*shape[:2], len(TRANSITIONS)), dtype=np.float64)
    reference = np.empty_like(observed)
    mappings = _reference_maps(strata, distances.shape[-1], draws, rng)
    for fit, arm, transition in np.ndindex(observed.shape):
        observed[fit, arm, transition], reference[fit, arm, transition] = _compare(
            graphs[fit, arm, transition], graphs[fit, arm, transition + 1], mappings[transition]
        )
    return observed, reference, graphs


def _subsample_differences(distances, strata, subsamples, draws):
    subset_rng = np.random.Generator(np.random.PCG64(SUBSAMPLE_SEED))
    reference_rng = np.random.Generator(np.random.PCG64(SUBSAMPLE_REFERENCE_SEED))
    counts = [4 * len(indices) // 5 for indices in strata]
    cohort_by_index = np.empty(distances.shape[-1], dtype=int)
    for i, indices in enumerate(strata):
        cohort_by_index[indices] = i
    differences = np.empty(subsamples, dtype=np.float64)
    for sample in range(subsamples):
        selection = np.sort(np.concatenate([
            subset_rng.choice(indices, count, replace=False)
            for indices, count in zip(strata, counts, strict=True)
        ]))
        # Shared data-independent selection for arms and fits. Keep inherited
        # family order for distance indexing and define strata in those indices.
        remapped_strata = tuple(np.flatnonzero(cohort_by_index[selection] == i) for i in range(len(strata)))
        obs, ref, _ = _panel(distances[..., selection[:, None], selection], remapped_strata, draws, reference_rng)
        delta = obs - ref
        differences[sample] = (delta[:, 1] - delta[:, 0]).mean()
    return differences, counts


def _summary(values):
    return {key: float(value) for key, value in zip(
        ("min", "q25", "median", "q75", "max"), np.quantile(values, (0, 0.25, 0.5, 0.75, 1)), strict=True
    )}


def _graph_summary(graph):
    size = len(graph.weights)
    return {
        "kth_radius": _summary(graph.kth_radius),
        "kth_to_next_gap": _summary(graph.kth_gap),
        "tied_across_cutoff": int(np.count_nonzero(graph.cutoff_tied)),
        "zero_kth_radius": int(np.count_nonzero(graph.kth_radius == 0)),
        "fractional_neighbors": int(np.count_nonzero(graph.mass < 1)),
        "max_radius_neighborhood_count": int(np.count_nonzero(graph.kth_radius == graph.kth_radius.max())),
        "all_off_diagonal_weights_uniform": graph.uniform,
        "observed_family_count": size,
        "certified_under_per_family_rms_tolerance": {
            str(delta): int(np.count_nonzero(graph.kth_gap > 4 * delta)) for delta in PROFILE_TOLERANCES
        },
    }


def _estimate(observed, reference):
    return {
        "observed_recurrence": float(observed),
        "randomized_mean_recurrence": float(reference),
        "alignment_adjusted_recurrence": float(observed - reference),
    }


def _gate(contrast, fit_contrasts, subsample_differences):
    primary_sign = int(np.sign(contrast))
    signs = np.sign(subsample_differences)
    agreement = int(np.count_nonzero(signs == primary_sign)) if primary_sign else 0
    gates = {
        "absolute_difference_at_least_material_threshold": bool(abs(contrast) >= MATERIAL_DIFFERENCE),
        "all_three_fits_have_same_nonzero_sign": bool(primary_sign and np.all(np.sign(fit_contrasts) == primary_sign)),
        "at_least_ninety_percent_subsamples_have_same_nonzero_sign": bool(
            MINIMUM_SIGN_DENOMINATOR * agreement >= MINIMUM_SIGN_NUMERATOR * len(signs)
        ),
    }
    return {
        "status": "material-fixed-panel-recurrence-difference" if all(gates.values()) else "material-difference-gate-missed",
        "criteria": gates,
        "silu_minus_linear_sign": primary_sign,
        "subsample_sign_counts": {"negative": int(np.count_nonzero(signs < 0)),
                                  "zero": int(np.count_nonzero(signs == 0)),
                                  "positive": int(np.count_nonzero(signs > 0))},
        "subsample_agreement_count": agreement,
        "subsample_total": len(signs),
    }


def _run(profiles, strata, *, reference_draws, subsamples, subsample_draws):
    families = profiles.shape[3]
    distances = np.empty((*profiles.shape[:3], families, families), dtype=np.float64)
    for idx in np.ndindex(profiles.shape[:3]):
        distances[idx] = squared_distances(profiles[idx])
    rng = np.random.Generator(np.random.PCG64(REFERENCE_SEED))
    observed, reference, graphs = _panel(distances, strata, reference_draws, rng)
    difference_by_transition = (observed - reference)[:, 1] - (observed - reference)[:, 0]
    fit_contrasts = difference_by_transition.mean(axis=1)
    primary = float(fit_contrasts.mean())
    subsample_differences, counts = _subsample_differences(distances, strata, subsamples, subsample_draws)
    return {
        "pooled_by_arm": {arm: _estimate(observed[:, i].mean(), reference[:, i].mean())
                          for i, arm in enumerate(ARMS)},
        "pooled_by_transition": {
            f"{first}-{last}": {
                "arms": {arm: _estimate(observed[:, i, j].mean(), reference[:, i, j].mean())
                         for i, arm in enumerate(ARMS)},
                "silu_minus_linear_adjusted": float(difference_by_transition[:, j].mean()),
            }
            for j, (first, last) in enumerate(TRANSITIONS)
        },
        "by_fit": {
            str(seed): {
                "silu_minus_linear_adjusted": float(fit_contrasts[s]),
                "silu_minus_linear_sign": int(np.sign(fit_contrasts[s])),
                "arms": {arm: {
                    "recurrence": _estimate(observed[s, i].mean(), reference[s, i].mean()),
                    "by_transition": {
                        f"{first}-{last}": _estimate(observed[s, i, j], reference[s, i, j])
                        for j, (first, last) in enumerate(TRANSITIONS)
                    },
                    "graph_by_age": {str(age): _graph_summary(graphs[s, i, j]) for j, age in enumerate(AGES)},
                } for i, arm in enumerate(ARMS)},
            }
            for s, seed in enumerate(SEEDS)
        },
        "silu_minus_linear_adjusted": primary,
        "subsample_families_by_cohort": dict(zip(COHORTS, counts, strict=True)),
        "subsample_silu_minus_linear_adjusted_distribution": _summary(subsample_differences),
        "decision": _gate(primary, fit_contrasts, subsample_differences),
    }


def analyze(profiles, cohorts, *, seeds, arms, ages):
    """Analyze an owner-authenticated common family axis in the fixed role order.

    No missing cells, family selection, options or tuning are admitted. The
    caller supplies axis labels and constructs a single authenticated family
    ordering for every fit, arm and age before entering this numerical layer.
    """
    if (tuple(seeds), tuple(arms), tuple(ages)) != (SEEDS, ARMS, AGES):
        raise ValueError("fixed seed, arm or age order changed")
    expected = (len(SEEDS), len(ARMS), len(AGES), sum(COHORT_SIZE), PROFILES)
    if (not isinstance(profiles, np.ndarray) or profiles.dtype != np.float64 or profiles.shape != expected
            or not np.isfinite(profiles).all() or np.any(profiles < 0) or np.any(profiles > 1)):
        raise ValueError("the complete finite binary64 [fit, arm, age, family, coordinate] panel is required")
    membership = np.asarray(cohorts)
    if membership.shape != (sum(COHORT_SIZE),):
        raise ValueError("one shared family-cohort vector required")
    strata = tuple(np.flatnonzero(membership == name) for name in COHORTS)
    if tuple(map(len, strata)) != COHORT_SIZE:
        raise ValueError("fixed linked and unlinked family counts changed")
    report = _run(profiles, strata, reference_draws=REFERENCE_DRAWS, subsamples=SUBSAMPLES,
                  subsample_draws=SUBSAMPLE_REFERENCE_DRAWS)
    return {
        "study": RESULT_STUDY,
        "families": int(sum(COHORT_SIZE)),
        "cohort_families": dict(zip(COHORTS, COHORT_SIZE, strict=True)),
        "fit_seeds": list(SEEDS),
        "arms": list(ARMS),
        "ages": list(AGES),
        "coordinates_per_family": PROFILES,
        "neighbors": NEIGHBORS,
        "distance_maximum_theoretical": 1.0,
        "reference_draws": REFERENCE_DRAWS,
        "reference_seed": REFERENCE_SEED,
        "subsamples": SUBSAMPLES,
        "subsample_seed": SUBSAMPLE_SEED,
        "subsample_reference_draws": SUBSAMPLE_REFERENCE_DRAWS,
        "subsample_reference_seed": SUBSAMPLE_REFERENCE_SEED,
        "material_absolute_difference": MATERIAL_DIFFERENCE,
        **report,
    }
