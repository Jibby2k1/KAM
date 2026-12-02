"""Pure generated-test helper for E354 fixed inputs. No filesystem or network I/O."""
from fractions import Fraction
from math import isfinite

import numpy as np

ALL = ("012", "021", "102", "120", "201", "210")
EVEN = ("012", "120", "201")
ODD = ("021", "102", "210")
TRIPLES = ("even", "odd")
CANDIDATES = (0, 1, 2)
MODES = {"six": ALL, "even": EVEN, "odd": ODD}
MAX_FLOAT32 = float(np.finfo(np.float32).max)


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def exact_value(value):
    number = ((isinstance(value, (int, np.integer)) and not isinstance(value, (bool, np.bool_)))
              or isinstance(value, float)
              or (isinstance(value, np.floating) and value.dtype.itemsize <= 8))
    require(number and abs(value) <= MAX_FLOAT32 and isfinite(value), "nonfinite_or_non_numeric_displayed_score")
    if isinstance(value, (int, np.integer)):
        return Fraction(int(value))
    return Fraction.from_float(float(value))



def exact_ties(values):
    top = max(values)
    return tuple(i for i, value in enumerate(values) if value == top)


def exact_row(displayed):
    require(set(displayed) == set(ALL), "incomplete_registered_S3_layouts")
    aligned = {}
    for order in ALL:
        row = displayed[order]
        require(len(row) == 3, "not_exact_three_displayed_scores")
        view = tuple(exact_value(row[order.index(str(j))]) for j in CANDIDATES)
        peak = max(view)
        aligned[order] = tuple(value - peak for value in view)
    means = {key: tuple(sum(aligned[layout][j] for layout in layouts) / len(layouts) for j in CANDIDATES)
             for key, layouts in MODES.items()}
    ties = {key: exact_ties(score) for key, score in means.items()}
    center = tuple((e + o) / 2 for e, o in zip(means["even"], means["odd"]))
    residual = tuple((e - o) / 2 for e, o in zip(means["even"], means["odd"]))
    require(center == means["six"], "exact_cyclic_centers_do_not_reconstruct_six")
    winner = ties["six"][0]
    rivals = [i for i in CANDIDATES if i != winner]
    gap_pairs = tuple((center[winner] - center[r], residual[winner] - residual[r], r) for r in rivals)
    joint_reserve = min(m - abs(j) for m, j, _ in gap_pairs)
    strict_guard = 0 < joint_reserve
    canonical_guard = all(abs(j) <= m if winner < rival else abs(j) < m for m, j, rival in gap_pairs)
    require(strict_guard == all(ties[k] == (winner,) for k in TRIPLES)
            and canonical_guard == all(ties[k][0] == winner for k in TRIPLES),
            "exact_multiclass_parity_certificate_mismatch")
    return {"ties": ties, "center": center, "residual": residual, "joint_reserve": joint_reserve,
            "strict_joint": strict_guard, "canonical_joint": canonical_guard,
            "competitor_abs_residual_max": max(abs(j) for _, j, _ in gap_pairs)}


def float_readouts(displayed):
    """Replay E350 np.float64 subtraction and layout-ordered mean on numeric inputs."""
    require(set(displayed) == set(ALL), "incomplete_registered_S3_layouts")
    aligned = {}
    shape = None
    for order in ALL:
        raw = np.asarray(displayed[order])
        require(raw.dtype.kind in "iuf" and raw.ndim == 2 and raw.shape[1] == 3
                and (shape is None or raw.shape == shape) and raw.shape[0] > 0,
                "invalid_matched_float64_reader_shape")
        view = np.asarray(raw, dtype=np.float64)[:, np.argsort(tuple(map(int, order)))]
        require(np.isfinite(view).all() and (np.abs(view) <= MAX_FLOAT32).all(), "float64_reader_score_outside_scope")
        aligned[order] = view - np.max(view, axis=1, keepdims=True)
        shape = raw.shape
    means = {key: np.mean(np.stack([aligned[layout] for layout in order], axis=0), axis=0)
             for key, order in MODES.items()}
    ties = {key: means[key] == np.max(means[key], axis=1, keepdims=True) for key in MODES}
    return means, ties


def matched_group_bootstrap(indicators, groups, *, draws=8192, seed=354350, chunk=128):
    """Common PCG64 resamples with first-ordinal group IDs and row-count denominators."""
    x = np.asarray(indicators, dtype=np.float64)
    require(x.ndim == 2 and len(x) == len(groups) and len(x) > 0 and np.isfinite(x).all()
            and type(draws) is int and draws > 0 and type(chunk) is int and chunk > 0,
            "invalid_group_bootstrap_panel")
    names = {}
    group_indices = np.asarray([names.setdefault(key, len(names)) for key in groups], dtype=np.int64)
    n = len(names)
    sizes = np.bincount(group_indices, minlength=n)
    sums = np.zeros((n, x.shape[1]), dtype=np.float64)
    np.add.at(sums, group_indices, x)
    resampled = np.empty((draws, x.shape[1]), dtype=np.float64)
    rng = np.random.default_rng(seed)
    for start in range(0, draws, chunk):
        stop = min(start + chunk, draws)
        selected = rng.integers(0, n, (stop - start, n))
        weights = np.asarray([np.bincount(row, minlength=n) for row in selected], dtype=np.int64)
        resampled[start:stop] = (weights @ sums) / (weights @ sizes)[:, None]
    return x.mean(axis=0), resampled


def joint_gate(grid, *, numeric_invariants_pass):
    expected = {(slot, parity) for slot in range(7) for parity in TRIPLES}
    require(type(numeric_invariants_pass) is bool and set(grid) == expected,
            "registered_fourteen_checkpoint_triple_cells_required")
    decisions = {}
    for key, row in grid.items():
        agreement, lower95, upper95, accuracy_lower90, accuracy_upper90 = row
        require(all(isfinite(x) for x in row) and 0 <= lower95 <= upper95 <= 1
                and 0 <= agreement <= 1 and -1 <= accuracy_lower90 <= accuracy_upper90 <= 1,
                "invalid_frozen_accuracy_or_agreement_interval")
        decisions[key] = (agreement >= 0.98 and lower95 >= 0.97
                          and -0.01 < accuracy_lower90 and accuracy_upper90 < 0.01)
    return bool(numeric_invariants_pass) and all(decisions.values()), decisions
