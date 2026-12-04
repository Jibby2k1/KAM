"""Finite checkpoint movement and family-cross-fitted distance strain."""

import numpy as np


STUDY = "kam-hotpot-archived-top4-held-family-metric-strain-v1"
SEEDS = (731201, 731211, 731221)
ARMS = ("top4-linear", "top4-silu")
AGES = (64, 128, 192, 256)
COHORTS = ("linked", "unlinked")
COHORT_SIZES = (68, 70)
DIMENSIONS = 32
FAMILIES = sum(COHORT_SIZES)
TRANSITIONS = tuple(f"{a}-{b}" for a, b in zip(AGES[:-1], AGES[1:], strict=True))
PRIMARY_TRANSITION = "192-256"
FOLD_SEED = 901277
MOTION_MINIMUM = 0.005
SPREAD_MINIMUM = 0.005
STRAIN_MAXIMUM = 0.10
LOW_MOTION = "little-motion-at-registered-resolution"
NEAR_SIMILARITY = "material-motion-compatible-with-common-similarity"
DEFORMATION = "material-motion-with-deformation-after-scale-fit"
DEGENERATE = "pair-spread-or-scale-insufficient-for-interpretation"


def require(condition, reason):
    if not condition:
        raise ValueError(reason)


def fixed_folds(strata):
    require(isinstance(strata, np.ndarray) and strata.dtype == np.uint8 and strata.shape == (FAMILIES,),
            "the single fixed uint8 family-strata axis is required")
    members = [np.flatnonzero(strata == index) for index in range(len(COHORTS))]
    require(tuple(map(len, members)) == COHORT_SIZES, "fixed linked and unlinked counts changed")
    rng = np.random.Generator(np.random.PCG64(FOLD_SEED))
    halves = [np.split(rng.permutation(group), 2) for group in members]
    return tuple(np.sort(np.concatenate(parts)) for parts in zip(*halves, strict=True))


def movement(early, late):
    units = late - early
    mean = units.mean(axis=0)
    total = float(np.mean(np.square(units)))
    shift = float(np.mean(np.square(mean)))
    centered = float(np.mean(np.square(units - mean)))
    require(abs(total - shift - centered) < 1e-14, "mean and centered movement fail the squared decomposition")
    return {
        "rms": float(np.sqrt(total)),
        "mean_displacement_rms": float(np.sqrt(shift)),
        "centered_displacement_rms": float(np.sqrt(centered)),
        "fraction_squared_motion_in_mean_displacement": shift / total if total > 0 else None,
    }


def pair_distances(profiles):
    first, second = np.triu_indices(len(profiles), k=1)
    return np.sqrt(np.square(profiles[first] - profiles[second]).mean(axis=1))


def fit_fold(early_fit, late_fit, early_held, late_held):
    fit_old, fit_new = pair_distances(early_fit), pair_distances(late_fit)
    held_old, held_new = pair_distances(early_held), pair_distances(late_held)
    fit_old_energy = float(np.sum(np.square(fit_old)))
    held_new_energy = float(np.sum(np.square(held_new)))
    scale = float(np.sum(fit_old * fit_new) / fit_old_energy) if fit_old_energy else None
    residual = held_new - scale * held_old if scale is not None else None
    squared_error = float(np.sum(np.square(residual))) if residual is not None else None
    return {
        "scale_fitted_on_opposite_fold": scale,
        "scale_fit_pairs": int(len(fit_old)),
        "held_pairs": int(len(held_old)),
        "scale_fit_old_pair_rms": float(np.sqrt(fit_old_energy / len(fit_old))),
        "scale_fit_late_pair_rms": float(np.sqrt(np.square(fit_new).mean())),
        "held_old_pair_rms": float(np.sqrt(np.square(held_old).mean())),
        "held_late_pair_rms": float(np.sqrt(held_new_energy / len(held_new))),
        "held_max_pair_residual_absolute": float(np.max(np.abs(residual))) if residual is not None else None,
        "held_squared_residual_sum": squared_error,
        "held_late_distance_squared_sum": held_new_energy,
        "held_strain": float(np.sqrt(squared_error / held_new_energy)) if held_new_energy and squared_error is not None else None,
        "held_movement": movement(early_held, late_held),
    }


def classify(raw_movement, folds):
    rms_fields = ("scale_fit_old_pair_rms", "scale_fit_late_pair_rms", "held_old_pair_rms", "held_late_pair_rms")
    usable = all(result["scale_fitted_on_opposite_fold"] is not None
                 and result["scale_fitted_on_opposite_fold"] > 0
                 and result["held_strain"] is not None
                 and all(result[key] >= SPREAD_MINIMUM for key in rms_fields)
                 for result in folds)
    if raw_movement < MOTION_MINIMUM:
        return LOW_MOTION, usable
    if not usable:
        return DEGENERATE, False
    if all(result["held_strain"] <= STRAIN_MAXIMUM for result in folds):
        return NEAR_SIMILARITY, True
    return DEFORMATION, True


def transition(earlier, later, folds):
    raw_movement = movement(earlier, later)
    cross_fits = []
    for held_index, held in enumerate(folds):
        opposite = folds[1 - held_index]
        part = fit_fold(earlier[opposite], later[opposite], earlier[held], later[held])
        cross_fits.append({"held_fold": held_index, "scale_fit_fold": 1 - held_index,
                           "held_families": int(len(held)), "scale_fit_families": int(len(opposite)), **part})
    energy = sum(part["held_late_distance_squared_sum"] for part in cross_fits)
    residuals = [part["held_squared_residual_sum"] for part in cross_fits]
    pooled = float(np.sqrt(sum(residuals) / energy)) if energy and all(x is not None for x in residuals) else None
    status, usable = classify(raw_movement["rms"], cross_fits)
    return {"motion": raw_movement, "folds": cross_fits, "pooled_held_strain": pooled,
            "strains_interpretable_at_registered_spread": usable, "classification": status}


def contrast(linear, nonlinear):
    first, second = linear["pooled_held_strain"], nonlinear["pooled_held_strain"]
    strain = second - first if linear["strains_interpretable_at_registered_spread"] and nonlinear[
        "strains_interpretable_at_registered_spread"] else None
    return {"motion_rms_silu_minus_linear": nonlinear["motion"]["rms"] - linear["motion"]["rms"],
            "held_strain_silu_minus_linear": strain}


def analyze(profiles, strata, *, seeds, arms, ages):
    """Report only finite aggregate observations from one prealigned sealed panel."""
    require((tuple(seeds), tuple(arms), tuple(ages)) == (SEEDS, ARMS, AGES), "fixed axis labels or order changed")
    shape = (len(SEEDS), len(ARMS), len(AGES), FAMILIES, DIMENSIONS)
    require(isinstance(profiles, np.ndarray) and profiles.dtype == np.float64 and profiles.shape == shape
            and np.isfinite(profiles).all() and np.all((profiles >= 0) & (profiles <= 1)),
            "the exact bounded binary64 profile cube is required")
    folds = fixed_folds(strata)
    fits = {}
    for fit, seed in enumerate(SEEDS):
        arms_by_fit = {arm: {name: transition(profiles[fit, index, age], profiles[fit, index, age + 1], folds)
                             for age, name in enumerate(TRANSITIONS)}
                       for index, arm in enumerate(ARMS)}
        fits[str(seed)] = {"arms": arms_by_fit,
                           "matched_contrasts": {name: contrast(arms_by_fit[ARMS[0]][name], arms_by_fit[ARMS[1]][name])
                                                 for name in TRANSITIONS}}
    late = [row["arms"][arm][PRIMARY_TRANSITION]["classification"] for row in fits.values() for arm in ARMS]
    joint = late[0] if len(set(late)) == 1 else "heterogeneous-across-fixed-fit-arm-cells"
    return {
        "study": STUDY,
        "fit_seeds": list(SEEDS), "arms": list(ARMS), "ages": list(AGES), "families": FAMILIES,
        "coordinates_per_family": DIMENSIONS,
        "families_per_fold": [dict(zip(COHORTS, (int(np.count_nonzero(strata[indices] == j))
                                              for j in range(len(COHORTS))), strict=True)) for indices in folds],
        "distance": "binary64_RMS_on_fixed_32_AUC_coordinates",
        "primary_transition": PRIMARY_TRANSITION, "descriptive_transitions": list(TRANSITIONS[:-1]),
        "fold_pcg64_seed": FOLD_SEED, "motion_rms_minimum": MOTION_MINIMUM,
        "pair_spread_rms_minimum": SPREAD_MINIMUM, "per_fold_held_strain_maximum": STRAIN_MAXIMUM,
        "by_fit": fits,
        "primary_fit_arm_cells_by_classification": {label: late.count(label)
                                                     for label in (LOW_MOTION, NEAR_SIMILARITY, DEFORMATION, DEGENERATE)},
        "primary_shared_classification": joint,
        "positive_motion_contrast_means": "more absolute finite SiLU profile movement on the fixed axes",
        "positive_strain_contrast_means": "more SiLU held distance deformation after a common-scale fit",
        "no_new_architecture_gate": True,
    }
