"""Pure E236 source-coordinate layouts and finite score comparisons."""

from collections import defaultdict
from dataclasses import dataclass

import numpy as np

from common import require


@dataclass(frozen=True)
class Work:
    width: int
    rows: tuple


def address(row):
    return row["id"], row["view"]


def original_work(grouped, total, batch):
    known = [(address(r), w) for w, z in grouped.items() for r in z]
    widths = dict(known)
    require(len(known) == len(widths) == 2 * total
            and set(widths) == {(i, order) for i in range(total) for order in (0, 1)},
            "historical original request pairing changed")
    work = [Work(w, tuple(z[start:start+batch])) for w, z in sorted(grouped.items()) for start in range(0, len(z), batch)]
    return work, widths


def width_promotions(task, original_widths):
    requests = defaultdict(list)
    for j, row in enumerate(task.rows):
        i, side = address(row)
        partner_width = original_widths[i, 1 - side]
        if partner_width > task.width:
            requests[partner_width].append(j)
    return tuple((Work(w, task.rows), tuple(samples)) for w, samples in sorted(requests.items()))


def rot(task, step):
    shift = step % len(task.rows)
    rotated = task.rows[shift:] + task.rows[:shift]
    inverse = tuple((old - shift) % len(task.rows) for old in range(len(task.rows)))
    return Work(task.width, rotated), inverse


def fp32_columns(values):
    q = np.asarray(values, dtype=np.float32)
    require(q.ndim == 2 and q.shape[1] == 2 and bool(np.isfinite(q).all()), "invalid finite BF16 label columns")
    return q


def bit_rows(a, b):
    x, y = fp32_columns(a), fp32_columns(b)
    require(x.shape == y.shape, "mismatched raw comparison shape")
    return (x.view(np.uint32) == y.view(np.uint32)).all(axis=1)


def margins(z):
    a = fp32_columns(z).astype(np.float64)
    return a[:, 0] - a[:, 1]


def margin_comparison(old, new, lock):
    old, new = np.asarray(old, dtype=np.float64), np.asarray(new, dtype=np.float64)
    require(old.shape == new.shape and old.ndim == 1 and np.isfinite(old).all() and np.isfinite(new).all(),
            "invalid same-coordinate aligned margin")
    n = len(old)
    if not n:
        return {"compared": 0, "eligible": False, "practical_threshold_passed": False}
    changes = int((np.sign(new) != np.sign(old)).sum())
    nll = max(float(np.max(np.abs(np.logaddexp(0., sign * old) - np.logaddexp(0., sign * new)))) for sign in (-1, 1))
    return {"compared": n, "eligible": True, "decision_sign_or_tie_changes": changes,
            "old_margin_ties": int((old == 0.).sum()), "new_margin_ties": int((new == 0.).sum()),
            "exact_margin_matches": int((old == new).sum()), "max_classwise_nll_shift": nll,
            "max_absolute_signed_margin_shift": float(np.max(np.abs(new - old))),
            "practical_threshold_passed": (changes / n <= lock["decision_mismatch_fraction_gate"]
                                           and nll <= lock["classwise_nll_gate"])}


def raw_comparison(old, new, lock):
    n = len(old)
    if not n:
        require(not len(new), "empty source scope got new predictions")
        return {"compared": 0, "eligible": False, "practical_threshold_passed": False}
    base, target = fp32_columns(old), fp32_columns(new)
    report = margin_comparison(margins(base), margins(target), lock)
    return {**report, "exact_two_column_bitwise_matches": int(bit_rows(base, target).sum()),
            "max_absolute_label_logit_shift": float(np.max(np.abs(base.astype(float)-target.astype(float))))}


def summary_for_factor(baseline, factor, lock, complete_pool=True):
    ordered = sorted(factor)
    require(set(factor) <= set(baseline), "factor changed native coordinates")
    changed = raw_comparison([baseline[k] for k in ordered], [factor[k] for k in ordered], lock)
    out = {"treated_views": changed}
    if complete_pool:
        before = np.asarray([baseline[k] for k in sorted(baseline)])
        after = np.asarray([factor.get(k, baseline[k]) for k in sorted(baseline)])
        b, a = (margins(x).reshape(-1, 2) for x in (before, after))
        out["all_case_mirror_pool_using_original_fallback"] = margin_comparison((b[:, 0] - b[:, 1])/2,
                                                                                 (a[:, 0] - a[:, 1])/2, lock)
    return out


def paired_wall(rows, lock):
    arr = np.asarray(rows, dtype=np.float64)
    require(arr.ndim == 4 and arr.shape[1:] == (lock["full_assembly_repeats"], 2, 2)
            and np.isfinite(arr).all() and (arr > 0).all(), "incomplete timing repetitions or bad clocks")
    result = {}
    r = np.random.default_rng(lock["bootstrap_seed"])
    draw = r.integers(0, len(arr), size=(lock["bootstrap_draws"], len(arr)))
    for dim, measure in enumerate(("host", "device")):
        base, lean = arr[:, :, 0, dim], arr[:, :, 1, dim]
        unit = np.log(lean / base).mean(axis=1)
        saving = float(1 - np.exp(float(np.median(unit))))
        values = 1 - np.exp(np.median(unit[draw], axis=1))
        quant = np.quantile(values, (.025, .975)).tolist()
        q0, q1 = [np.quantile(x * 1000, (.5, .95)).tolist() for x in (base, lean)]
        result[measure] = {"original_ms_p50_p95": q0, "full_only_ms_p50_p95": q1, "paired_median_saving": saving,
                           "paired_work_unit_conditional_95": quant, "p95_no_regression": q1[1] <= q0[1]}
    return result
