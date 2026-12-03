#!/usr/bin/env python3
"""Exact generated experiment for E705. Uses only the Python standard library."""

from __future__ import annotations

from bisect import bisect_left
from collections import Counter
from dataclasses import dataclass
from fractions import Fraction as Q
from hashlib import sha256
import json
from pathlib import Path


PROSPECT = "c15cd39747738b5b4cf11d3df122e1c26d06ad9913ce81e546755c708ab9a403"
A = 32
GRID = tuple(Q(i, 64) for i in range(4, 61))
RATIOS = (Q(1, 4), Q(1, 2), Q(1), Q(2), Q(4))
PROBE_RATIO = Q(1, 32)
BUDGET = 4
POLICIES = ("default", "static", "adaptive")


@dataclass(frozen=True)
class Comparison:
    gadget: int
    x: int
    y: int
    x_base: Q
    y_base: Q

    @property
    def threshold(self):
        return self.y_base / self.x_base

    def strict_sign(self, u):
        diff = u * self.x_base - self.y_base
        return (diff > 0) - (diff < 0)


@dataclass(frozen=True)
class Interval:
    lower: Q
    upper: Q
    lower_open: bool = False
    upper_open: bool = False

    def observe(self, threshold, sign):
        assert sign in (-1, 1)
        if sign == 1 and threshold >= self.lower:
            return Interval(threshold, self.upper, True, self.upper_open)
        if sign == -1 and threshold <= self.upper:
            return Interval(self.lower, threshold, self.lower_open, True)
        return self

    def contains(self, value):
        return ((self.lower < value if self.lower_open else self.lower <= value)
                and (value < self.upper if self.upper_open else value <= self.upper))


def odds(mass):
    return mass / (1-mass)


def group_mass(u, ratio=Q(1)):
    weighted = ratio*u
    return weighted / (1+weighted)


def independent_transfer(q, ratio):
    return ratio*q / (1-q+ratio*q)


PRIOR = Interval(odds(GRID[0]), odds(GRID[-1]))


def compare_pairs(gadget, crossed):
    tau = odds(GRID[gadget])
    x = (Q(A), Q(1, A))
    y = (tau / A, tau * A)
    order = (1, 0) if crossed else (0, 1)
    return tuple(Comparison(gadget, i, j, x[i], y[j]) for i, j in enumerate(order))


def nearest(target, interior):
    return min(interior, key=lambda idx: (abs(GRID[idx]-target), GRID[idx]))


def static_choices():
    width = GRID[-1] - GRID[0]
    return tuple(nearest(GRID[0] + width*Q(j, BUDGET+1), range(1, len(GRID)-1))
                 for j in range(1, BUDGET+1))


def adaptive_choices(feedback):
    """Read just the selected comparison's winner each round."""
    lower, upper = 0, len(GRID)-1
    path = []
    history = []
    for _ in range(BUDGET):
        midpoint = (GRID[lower]+GRID[upper])/2
        chosen = nearest(midpoint, range(lower+1, upper))
        label = feedback(chosen)
        assert type(label) is int and label in (-1, 1)
        path.append(chosen)
        history.append(label)
        if label == 1:
            lower = chosen
        else:
            upper = chosen
    return tuple(path), tuple(history)


def physical_tape(crossed):
    return tuple(pair for idx in range(len(GRID)) for pair in compare_pairs(idx, idx in crossed))


def observations(tape, u):
    return tuple(pair.strict_sign(u) for pair in tape)


def exact_certificate(tape, labels):
    limits = PRIOR
    for pair, label in zip(tape, labels, strict=True):
        limits = limits.observe(pair.threshold, label)
    assert limits.lower < limits.upper
    return limits


def independent_adaptive_tree():
    """Materialize the full decision tree without accessing any of the worlds or labels."""
    table = {}

    def visit(lower, upper, path, prefix):
        if len(path) == BUDGET:
            table[prefix] = (tuple(path), lower, upper)
        else:
            # Equally spaced grid with ties to the smaller integer coordinate.
            cut = (lower+upper)//2
            assert lower < cut < upper
            visit(lower, cut, path + [cut], prefix + (-1,))
            visit(cut, upper, path + [cut], prefix + (1,))
    visit(0, len(GRID)-1, [], ())
    assert len(table) == 2**BUDGET
    return table


def independent_cell(crossed, truth):
    choices = sorted((GRID[0], GRID[-1], *(GRID[j] for j in crossed)))
    at = bisect_left(choices, truth)
    return choices[at-1], choices[at]


def widths(interval, ratios):
    return tuple(group_mass(interval.upper, rho)-group_mass(interval.lower, rho) for rho in ratios)


def verify_alternatives(tape, labels, limits, crossed, policy, readout_extrema):
    for n in (4, 16, 256, 4096):
        span = limits.upper - limits.lower
        lo = limits.lower + span/n
        hi = limits.upper - span/n
        for alternative in (lo, hi):
            assert limits.contains(alternative)
            assert observations(tape, alternative) == labels
            if policy == "adaptive":
                assert adaptive_choices(lambda idx: compare_pairs(idx, True)[0].strict_sign(alternative))[0] == crossed
        for rho, extent in zip((*RATIOS, PROBE_RATIO), readout_extrema, strict=True):
            actual = group_mass(hi, rho) - group_mass(lo, rho)
            assert 0 < actual < extent
    for cut, is_open in ((limits.lower, limits.lower_open), (limits.upper, limits.upper_open)):
        assert (observations(tape, cut) == labels) == (not is_open)


def key_inventory(tape):
    return Counter((pair.gadget, group, index, weight)
                   for pair in tape for group, index, weight in (
                       ("X", pair.x, pair.x_base), ("Y", pair.y, pair.y_base)))


def audit_geometry():
    roster = key_inventory(physical_tape(()))
    assert len(roster) == len(GRID)*4 and set(roster.values()) == {1}
    for i in range(len(GRID)):
        tau = odds(GRID[i])
        bounds = tuple(row.threshold for row in compare_pairs(i, False))
        repeats = tuple(row.threshold for row in compare_pairs(i, True))
        assert bounds == (tau/A**2, tau*A**2) and repeats == (tau, tau)
        assert bounds[0] < PRIOR.lower < PRIOR.upper < bounds[1]
    # Two native keys with X:Y base 1:32, paired with indicator values (1,0).
    assert PRIOR.upper * PROBE_RATIO < 1
    return roster


def audit_tape(tape, crossed, roster):
    assert len(tape) == 2*len(GRID) and key_inventory(tape) == roster
    actual_crossed = {row.gadget for row in tape if row.x != row.y}
    assert actual_crossed == set(crossed)
    assert sum(row.x != row.y for row in tape) == 2*len(crossed)


def summarize(exact_values):
    mean = sum(exact_values, Q(0)) / len(exact_values)
    return {"uniform_world_mean_width": str(mean), "maximum_world_width": str(max(exact_values)),
            "minimum_world_width": str(min(exact_values))}


def run():
    prospect = Path(__file__).resolve().parent / "FROZEN_PROSPECTIVE_E705.md"
    assert sha256(prospect.read_bytes()).hexdigest() == PROSPECT
    roster = audit_geometry()
    world_masses = tuple(low + (high-low)*offset for low, high in zip(GRID, GRID[1:])
                         for offset in (Q(1, 3), Q(2, 3)))
    assert len(set(world_masses)) == len(world_masses) == 112
    assert not set(world_masses).intersection(GRID)
    fixed = static_choices()
    assert tuple(int(GRID[j]*64) for j in fixed) == (15, 26, 38, 49)
    adaptive_tree = independent_adaptive_tree()
    readouts = {policy: {rho: [] for rho in (*RATIOS, PROBE_RATIO)} for policy in POLICIES}
    version_cells = {policy: Counter() for policy in POLICIES}
    adaptive_locations = Counter()
    invariant_default_signs = set()
    for mass in world_masses:
        true_u = odds(mass)
        adaptive, history = adaptive_choices(lambda idx: compare_pairs(idx, True)[0].strict_sign(true_u))
        assert adaptive == adaptive_tree[history][0]
        assert len(set(adaptive)) == BUDGET
        adaptive_locations.update(int(64*GRID[i]) for i in adaptive)
        for policy, crossing in (("default", ()), ("static", fixed), ("adaptive", adaptive)):
            assert len(crossing) == (0 if policy == "default" else BUDGET)
            tape = physical_tape(crossing)
            audit_tape(tape, crossing, roster)
            labels = observations(tape, true_u)
            assert 0 not in labels
            if policy == "default":
                invariant_default_signs.add(labels)
            crossed_set = set(crossing)
            for gadget in range(len(GRID)):
                pair_signs = labels[2*gadget:2*gadget+2]
                if gadget in crossed_set:
                    assert pair_signs[0] == pair_signs[1]
                else:
                    assert pair_signs == (1, -1)
            limits = exact_certificate(tape, labels)
            assert limits.contains(true_u)
            low, high = independent_cell(crossing, mass)
            if policy == "adaptive":
                _, low_idx, high_idx = adaptive_tree[history]
                assert (low, high) == (GRID[low_idx], GRID[high_idx])
            assert (group_mass(limits.lower), group_mass(limits.upper)) == (low, high)
            assert (limits.lower_open, limits.upper_open) == (low != GRID[0], high != GRID[-1])
            assert PRIOR.lower <= limits.lower < limits.upper <= PRIOR.upper

            ratio_width = widths(limits, (*RATIOS, PROBE_RATIO))
            for rho, width in zip((*RATIOS, PROBE_RATIO), ratio_width, strict=True):
                l = independent_transfer(low, rho)
                h = independent_transfer(high, rho)
                assert l < group_mass(true_u, rho) == independent_transfer(mass, rho) < h
                assert width == h-l and width > 0
                readouts[policy][rho].append(width)
            verify_alternatives(tape, labels, limits, crossing, policy, ratio_width)
            version_cells[policy][(low, high)] += 1

    assert len(invariant_default_signs) == 1
    summaries = {policy: {str(rho): summarize(values) for rho, values in readouts[policy].items() if rho in RATIOS}
                 for policy in POLICIES}
    for policy, cells in version_cells.items():
        assert all(worlds == 2*int((high-low)*64) for (low, high), worlds in cells.items())
    distribution = {policy: dict(sorted(Counter(str(int((b-a)*64)) for a, b in names).items()))
                    for policy, names in version_cells.items()}

    neutral_discrete_lower = {}
    for policy, max_leaves in (("default", 1), ("static", BUDGET+1), ("adaptive", 2**BUDGET)):
        # All grid cells have the same world mass. Balanced integer leaf widths minimize sum of squares.
        small, remainder = divmod(len(GRID)-1, max_leaves)
        mean_lower = Q((max_leaves-remainder)*small**2+remainder*(small+1)**2, (len(GRID)-1)*64)
        worst_lower = Q(small+bool(remainder), 64)
        assert summaries[policy]["1"]["uniform_world_mean_width"] == str(mean_lower)
        assert summaries[policy]["1"]["maximum_world_width"] == str(worst_lower)
        neutral_discrete_lower[policy] = {
            "leaf_limit": max_leaves, "minimum_possible_uniform_world_mean_width": str(mean_lower),
            "minimum_possible_maximum_world_width": str(worst_lower),
            "achieves_both_for_ratio_1": True,
        }

    return {
        "study": "kam-e705-radial-sign-identifiability-v1",
        "prospective_sha256": PROSPECT,
        "a": A, "first_last_threshold_mass": [str(GRID[0]), str(GRID[-1])],
        "gadgets": len(GRID), "strict_comparisons_per_world_policy": 2*len(GRID),
        "physical_key_appearances_per_world_policy": len(roster),
        "worlds": len(world_masses), "interior_grid_cells": len(GRID)-1,
        "crossed_gadgets_per_world": {"default": 0, "static": BUDGET, "adaptive": BUDGET},
        "distinct_sign_bits_per_crossed_gadget": 1,
        "static_grid_numerators": [int(GRID[idx]*64) for idx in fixed],
        "adaptive_grid_numerator_counts": dict(sorted(adaptive_locations.items())),
        "version_cells_by_number_of_original_grid_cells": distribution,
        "readout_widths": summaries,
        "neutral_grid_budget_lower_bounds": neutral_discrete_lower,
        "fixed_high_gap_probe": {"x_to_y_base_ratio": str(PROBE_RATIO), "ordered_keys": ["Y", "X"],
                                 "widths": {name: summarize(bank[PROBE_RATIO]) for name, bank in readouts.items()}},
        "exact_matching_and_per_key_marginals": True,
        "arc_labels_duplicate_only_in_crossed_gadgets": True,
        "adaptive_order_replayed_by_sign_only_decision_tree": True,
        "truth_and_both_near_ends_verified_against_every_observed_comparison": True,
        "strict_interval_open_boundaries_verified": True,
        "readout_transform_independently_verified": True,
        "no_statistical_sampling_claim": True,
    }


if __name__ == "__main__":
    print(json.dumps(run(), sort_keys=True, separators=(",", ":"), allow_nan=False))
