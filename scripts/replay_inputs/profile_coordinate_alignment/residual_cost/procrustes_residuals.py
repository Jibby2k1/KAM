"""Exact direction and move cost of the represented held Procrustes rows."""

from collections import Counter
from dataclasses import dataclass
from fractions import Fraction
import math

import numpy as np


LATE = "192-256"
NO_MOVE = "zero_move"
NONPOSITIVE = "nonpositive_residual_alignment"
OVERSHOOT = "positive_alignment_overshoot"
OTHER = "nonnegative_full_gain"
CATEGORIES = (NO_MOVE, NONPOSITIVE, OVERSHOOT, OTHER)
U = Fraction(1, 2**52)
ETA = Fraction(1, 2**1074)


def require(condition, reason):
    if not condition:
        raise ValueError(reason)


def rational(value):
    return {"numerator": value.numerator, "denominator": value.denominator}


def kind(alignment, movement):
    require(movement >= 0, "a squared movement cannot be negative")
    if movement == 0:
        require(alignment == 0, "a zero move picked up nonzero residual pairing")
        return NO_MOVE
    if alignment <= 0:
        return NONPOSITIVE
    return OVERSHOOT if 2 * alignment < movement else OTHER


@dataclass(frozen=True)
class Terms:
    alignment: Fraction
    movement: Fraction
    identity_sse: Fraction
    mapped_sse: Fraction
    bilinear_trace_change: Fraction
    prediction_energy_change: Fraction

    @property
    def gain(self):
        return self.identity_sse - self.mapped_sse

    @property
    def classification(self):
        return kind(self.alignment, self.movement)

    def verify(self):
        require(self.identity_sse >= 0 and self.mapped_sse >= 0
                and self.gain == 2 * self.alignment - self.movement
                and self.gain == 2 * self.bilinear_trace_change - self.prediction_energy_change,
                "the independently accumulated exact gain identities disagree")


def inventory(early, late, predicted):
    """Lift each represented binary64 word before subtracting any residual."""
    arrays = (early, late, predicted)
    require(all(isinstance(x, np.ndarray) and x.dtype == np.float64 and x.ndim == 2
                and x.shape == early.shape and x.size and np.isfinite(x).all() for x in arrays),
            "the replay needs three aligned nonempty finite binary64 row matrices")
    codes = [tuple(float(word).as_integer_ratio() for word in x.flat) for x in arrays]
    unit = max(denominator for sequence in codes for _, denominator in sequence)
    bases, targets, predictions = (
        tuple(numerator * (unit // denominator) for numerator, denominator in sequence) for sequence in codes
    )
    rows = []
    for lo in range(0, early.size, early.shape[1]):
        hi = lo + early.shape[1]
        pairing = movement = identity_sse = mapped_sse = trace = energy = 0
        for x, y, p in zip(bases[lo:hi], targets[lo:hi], predictions[lo:hi], strict=True):
            r, d = y - x, p - x
            pairing += r * d
            movement += d * d
            identity_sse += (y - x)**2
            mapped_sse += (y - p)**2
            trace += y * d
            energy += p**2 - x**2
        row = pairing, movement, identity_sse, mapped_sse, trace, energy
        rows.append(row)
    total = Terms(*(Fraction(sum(column), unit**2) for column in zip(*rows, strict=True)))
    total.verify()

    categories = Counter(kind(row[0], row[1]) for row in rows)
    other_positive = sum(2 * row[0] > row[1] and row[1] > 0 for row in rows)
    other_tied = sum(2 * row[0] == row[1] and row[1] > 0 for row in rows)
    require(sum(categories.values()) == len(rows) and categories[OTHER] == other_positive + other_tied,
            "the per-family threshold split does not close")
    return total, dict.fromkeys(CATEGORIES, 0) | categories, other_positive, other_tied


def mse_replay_allowance(exact_sse, count):
    """Envelope total error in original subtraction/square/nonnegative-mean reduction."""
    require(type(count) is int and 0 < count < 2**20 and exact_sse >= 0,
            "unsupported original MSE inventory")
    return 16 * (count + 4) * U * exact_sse + 16 * (count + 1) * ETA


def report(early, late, predicted, *, identity_mse, mapped_mse):
    terms, categories, helped, tied = inventory(early, late, predicted)
    require(all(type(value) is float and math.isfinite(value) and value >= 0.
                for value in (identity_mse, mapped_mse)), "the original replay produced invalid MSE")
    count = early.size
    rounded_identity = count * Fraction.from_float(identity_mse)
    rounded_mapped = count * Fraction.from_float(mapped_mse)
    budget_identity = mse_replay_allowance(terms.identity_sse, count)
    budget_mapped = mse_replay_allowance(terms.mapped_sse, count)
    require(abs(terms.identity_sse - rounded_identity) <= budget_identity
            and abs(terms.mapped_sse - rounded_mapped) <= budget_mapped,
            "exact represented SSE falls outside conservative original MSE rounding envelope")
    rounded_gain = rounded_identity - rounded_mapped
    gain_budget = budget_identity + budget_mapped
    require(abs(terms.gain - rounded_gain) <= gain_budget, "combined original gain budget did not close")
    condition = ((2 * abs(terms.alignment) + terms.movement) / abs(terms.gain)
                 if terms.gain else None)
    return {
        "classification": terms.classification,
        "other_is_strictly_helpful": terms.classification == OTHER and terms.gain > 0,
        "other_is_exact_break_even": terms.classification == OTHER and terms.gain == 0,
        "families": early.shape[0],
        "coordinates": early.shape[1],
        "family_direction_counts": categories,
        "family_strict_help_counts": helped,
        "family_moving_break_even_counts": tied,
        "identity_sse": rational(terms.identity_sse),
        "mapped_sse": rational(terms.mapped_sse),
        "residual_move_inner_product": rational(terms.alignment),
        "move_energy": rational(terms.movement),
        "sse_gain": rational(terms.gain),
        "relative_gain": rational(terms.gain / terms.identity_sse) if terms.identity_sse else None,
        "two_alignment_over_move": rational(2 * terms.alignment / terms.movement) if terms.movement else None,
        "bilinear_trace_change": rational(terms.bilinear_trace_change),
        "represented_prediction_energy_change": rational(terms.prediction_energy_change),
        "cancellation_condition": rational(condition) if condition is not None else None,
        "original_mse_rounding_gain_envelope": rational(gain_budget),
        "rounded_gain_sign_certified": abs(rounded_gain) > gain_budget,
    }


def map_report(alignment, x, y, model, prior, identity_mse):
    if model.matrix is None:
        require(prior["held_rms_auc"] is None and prior["identity_sse_reduction_fraction"] is None
                and prior["status"] == model.status, "unresolved map changed its original held status")
        return {"classification": "unresolved_map", "status": model.status, "rank": model.rank}
    predicted = x @ model.matrix
    mapped_mse = alignment._mse(x, y, model.matrix)
    require(float(np.sqrt(mapped_mse)) == prior["held_rms_auc"]
            and alignment._gain(identity_mse, mapped_mse) == prior["identity_sse_reduction_fraction"],
            "the particular represented aligned prediction failed original held parity")
    require(alignment._mse(predicted, y) == mapped_mse, "the represented map product failed original MSE replay")
    result = report(x, y, predicted, identity_mse=identity_mse, mapped_mse=mapped_mse)
    return {"status": model.status, "rank": model.rank, **result}


def decompose_panel(panel, ancestor, alignment):
    alignment._validate(panel.profiles, panel.strata, panel.folds, panel.scales)
    cuts = tuple(alignment.RANK_CUTS)
    require(cuts == (1e-9, 1e-8, 1e-7) and tuple(panel.ages[-2:]) == (192, 256)
            and tuple(panel.arms) == alignment.GEOMETRY_ARMS, "the registered late/rank shape differs")
    cells = [cell for cell in ancestor["cells"] if cell["transition"] == LATE]
    by_identity = {(cell["seed"], cell["arm"], cell["held_fold"]): cell for cell in cells}
    require(len(cells) == len(by_identity) == len(panel.seeds) * len(panel.arms) * 2,
            "the complete original paired late cell roster is required")
    result = []
    for seed_index, seed in enumerate(panel.seeds):
        for fold_index, held in enumerate(panel.folds):
            fitter = panel.folds[1 - fold_index]
            scales = panel.scales[seed_index, :, -1, fold_index]
            fitted_rows = [
                alignment._fit_held(arm_rows[-2], arm_rows[-1], fitter, held, scales[arm_index])
                for arm_index, arm_rows in enumerate(panel.profiles[seed_index])
            ]
            maps = []
            for x_fit, y_fit, _, _ in fitted_rows:
                svd = alignment._cross_svd(x_fit, y_fit)
                maps.append(tuple(alignment.identified_map(svd, cut) for cut in cuts))
            for arm_index, arm in enumerate(panel.arms):
                key = (int(seed), arm, fold_index)
                require(key in by_identity, "a registered seed/arm/fold lacked its original public cell")
                prior = by_identity[key]
                require(prior["fitter_fold"] == 1 - fold_index and prior["held_families"] == len(held)
                        and prior["fit_families"] == len(fitter) and prior["archived_scale"] == float(scales[arm_index]),
                        "the original recipient fold or its fitted scale differs")
                _, _, x, y = fitted_rows[arm_index]
                identity_mse = alignment._mse(x, y)
                require(float(np.sqrt(identity_mse)) == prior["identity"]["held_rms_auc"],
                        "represented identity prediction failed original held parity")
                rows_by_role = {}
                for role, role_maps in (("own_map", maps[arm_index]), ("opposite_arm_map", maps[1 - arm_index])):
                    require(alignment._audits(x, y, identity_mse, role_maps) == prior[role],
                            "the original cutoff audit or transfer map differs")
                    rows_by_role[role] = [
                        {"relative_rank_cut": cut, **map_report(alignment, x, y, model, old, identity_mse)}
                        for cut, model, old in zip(cuts, role_maps, prior[role], strict=True)
                    ]
                paired = []
                for own, opposite in zip(rows_by_role["own_map"], rows_by_role["opposite_arm_map"], strict=True):
                    first, second = own.get("relative_gain"), opposite.get("relative_gain")
                    difference = (Fraction(**first) - Fraction(**second)) if first is not None and second is not None else None
                    paired.append({"relative_rank_cut": own["relative_rank_cut"],
                                   "own_minus_opposite_relative_gain": None if difference is None else rational(difference)})
                result.append({"seed": key[0], "arm": arm, "held_fold": fold_index, "transition": LATE,
                               "held_families": len(held), "paired_by_relative_rank_cut": paired, **rows_by_role})
    counts = {}
    for role in ("own_map", "opposite_arm_map"):
        counts[role] = [
            {"relative_rank_cut": cut, "cell_classification_counts": dict.fromkeys((*CATEGORIES, "unresolved_map"), 0) |
             Counter(cell[role][cut_index]["classification"] for cell in result)}
            for cut_index, cut in enumerate(cuts)
        ]
    return {"cells": result, "classification_counts_by_map_and_cut": counts}
