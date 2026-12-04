"""Score a fixed native 2Wiki recurrence replication from authenticated abstract profiles."""

import numpy as np

import trajectory_recurrence as base


COHORTS = ("unlinked", "linked")
SIZES = (148, 19)
DRAW_SEEDS = (901281, 901283)
REFERENCE_DRAWS = 4_096
SUBSAMPLE_SEED = 901285
SUBSAMPLE_REFERENCE_SEED = 901287
SUBSAMPLE_DRAWS = 256
SUBSAMPLE_SIZE = 118
THRESHOLD = 0.10


def require(condition, reason):
    if not condition:
        raise ValueError(reason)


def distance_grid(profiles):
    families = profiles.shape[3]
    distance = np.empty((*profiles.shape[:3], families, families), dtype=np.float64)
    for idx in np.ndindex(profiles.shape[:3]):
        distance[idx] = base.squared_distances(profiles[idx])
    return distance


def session(distance, reference_draws, generator):
    stratum = (np.arange(distance.shape[-1]),)
    return base._panel(distance, stratum, reference_draws, generator)


def change(observed, reference):
    adjusted = observed - reference
    return adjusted[..., -1] - adjusted[..., 0]


def describe(obs, ref, graphs):
    diffs = change(obs, ref)
    arm_estimates = {}
    for a, arm in enumerate(base.ARMS):
        arm_estimates[arm] = {
            "temporal_change": float(diffs[:, a].mean()),
            "temporal_change_by_fit": {str(seed): float(diffs[s, a]) for s, seed in enumerate(base.SEEDS)},
            "by_transition": {f"{first}-{last}": base._estimate(obs[:, a, j].mean(), ref[:, a, j].mean())
                              for j, (first, last) in enumerate(base.TRANSITIONS)},
            "by_fit": {
                str(seed): {
                    f"{first}-{last}": base._estimate(obs[s, a, j], ref[s, a, j])
                    for j, (first, last) in enumerate(base.TRANSITIONS)
                } for s, seed in enumerate(base.SEEDS)
            },
            "tied_cutoffs_by_fit_and_age": {
                str(seed): {str(age): int(np.count_nonzero(graphs[s, a, t].cutoff_tied))
                            for t, age in enumerate(base.AGES)} for s, seed in enumerate(base.SEEDS)
            },
        }
    return {"arms": arm_estimates,
            "silu_minus_linear_temporal_change": float((diffs[:, 1] - diffs[:, 0]).mean()),
            "silu_minus_linear_temporal_change_by_fit": {
                str(seed): float(diffs[s, 1] - diffs[s, 0]) for s, seed in enumerate(base.SEEDS)
            }}


def subset_changes(distance, subset_size, samples, reference_draws):
    sample_rng = np.random.Generator(np.random.PCG64(SUBSAMPLE_SEED))
    reference_rng = np.random.Generator(np.random.PCG64(SUBSAMPLE_REFERENCE_SEED))
    pool_size = distance.shape[-1]
    chronological_gains = np.empty((samples, len(base.ARMS)), dtype=np.float64)
    for sample in range(samples):
        selection = np.sort(sample_rng.choice(pool_size, subset_size, replace=False))
        obs, ref, _ = session(distance[..., selection[:, None], selection], reference_draws, reference_rng)
        chronological_gains[sample] = change(obs, ref).mean(axis=0)
    return chronological_gains


def decision(gains, subsamples):
    positive = int(np.count_nonzero(np.all(subsamples > 0, axis=1)))
    criteria = {"both_arms_clear_ten_points": bool(np.all(gains.mean(axis=0) >= THRESHOLD)),
                "every_fit_positive_in_both_arms": bool(np.all(gains > 0)),
                "at_least_ninety_percent_joint_positive_subsamples": 10 * positive >= 9 * len(subsamples)}
    return {"status": "shared-stabilization-replicated" if all(criteria.values()) else "replication-gate-missed",
            "criteria": criteria, "joint_positive_subsamples": positive, "subsamples": len(subsamples),
            "temporal_change_subsample_distribution_by_arm": {
                arm: base._summary(subsamples[:, a]) for a, arm in enumerate(base.ARMS)
            }}


def analyze(profiles, strata, *, seeds, arms, ages):
    require((tuple(seeds), tuple(arms), tuple(ages)) == (base.SEEDS, base.ARMS, base.AGES),
            "the full frozen matched state grid is required")
    require(type(profiles) is np.ndarray and profiles.shape == (3, 2, 4, sum(SIZES), base.PROFILES)
            and profiles.dtype == np.float64 and np.isfinite(profiles).all()
            and np.all(profiles >= 0) and np.all(profiles <= 1), "invalid fixed score-profile roster")
    membership = np.asarray(strata)
    indices = tuple(np.flatnonzero(membership == name) for name in COHORTS)
    require(membership.shape == (sum(SIZES),) and tuple(map(len, indices)) == SIZES,
            "the fixed 2Wiki family cohorts differ")
    results = {}
    for cohort, selected, seed in zip(COHORTS, indices, DRAW_SEEDS, strict=True):
        distances = distance_grid(profiles[..., selected, :])
        rng = np.random.Generator(np.random.PCG64(seed))
        observed, reference, graphs = session(distances, REFERENCE_DRAWS, rng)
        results[cohort] = {"family_count": len(selected), **describe(observed, reference, graphs)}
        if cohort == COHORTS[0]:
            fits = change(observed, reference)
            subset = subset_changes(distances, SUBSAMPLE_SIZE, SUBSAMPLE_DRAWS, SUBSAMPLE_DRAWS)
            results[cohort]["decision"] = decision(fits, subset)
    return {"study": "kam-twowiki-native-neighbor-replication-v1",
            "fit_seeds": list(base.SEEDS), "arms": list(base.ARMS), "ages": list(base.AGES),
            "rank_coordinates": base.PROFILES, "neighbors": base.NEIGHBORS, "primary_cohort": COHORTS[0],
            "pooled_reference_draws": REFERENCE_DRAWS, "pooled_reference_seeds": dict(zip(COHORTS, DRAW_SEEDS, strict=True)),
            "primary_subsampling": {"families": SUBSAMPLE_SIZE, "draws": SUBSAMPLE_DRAWS, "seed": SUBSAMPLE_SEED,
                                    "per_subset_reference_draws": SUBSAMPLE_DRAWS, "reference_seed": SUBSAMPLE_REFERENCE_SEED},
            "primary_practical_threshold": THRESHOLD, "cohorts": results}
