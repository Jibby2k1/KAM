"""Prospective E176 matching and grouped held-out inference. No model or I/O imports."""
from itertools import combinations
from statistics import median

import numpy as np


ARMS = ("kam", "dot")
AGES = (0, 1, 2, 4, 6, 8, 10, 12, 14, 16, 20, 24, 28, 32, 36, 40, 44, 48, 52, 56, 60, 64)
TARGET = .015


def _gain(path):
    start = path["new_nll"]["0"]
    return {i: start - path["new_nll"][str(i)] for i in AGES}


def _development(path):
    old_changes = {
        i: sum(path[f"{domain}_nll"][str(i)] - path[f"{domain}_nll"]["0"] for domain in ("wiki", "code")) / 2
        for i in AGES
    }
    return _gain(path), old_changes


def _slopes(paths):
    by_seed = {}
    for seed, path in paths.items():
        gains, old = _development(path)
        slopes, supported = [], []
        for a, b in combinations(AGES, 2):
            va, vb = gains[a], gains[b]
            if .005 <= min(va, vb) <= max(va, vb) <= .025 and abs(vb - va) >= .004:
                slopes.append((old[b] - old[a]) / (vb - va))
                supported.extend((va, vb))
        by_seed[seed] = {"pairs": len(slopes), "median": median(slopes) if slopes else None,
                         "support_min": min(supported) if supported else None,
                         "support_max": max(supported) if supported else None}
    usable = [row for row in by_seed.values() if row["pairs"]]
    observed = ([min(row["support_min"] for row in usable), max(row["support_max"] for row in usable)]
                if usable else None)
    ready = (len(usable) >= 2 and sum(row["pairs"] for row in usable) >= 3 and
             observed[0] < TARGET < observed[1])
    return {"eligible": bool(ready), "by_seed": by_seed,
            "observed_gain_range": observed,
            "beta": median(row["median"] for row in usable) if ready else None}


def select(paths):
    """Choose checkpoint ages with development likelihoods and pure fit time only."""
    seeds = list(paths)
    assert len(seeds) == 3 and all(set(path) == set(ARMS) for path in paths.values())
    fixed, acquired, compute = {}, {}, {}
    gain64 = {arm: {} for arm in ARMS}
    budget = min(arm["fit_s"]["64"] for pair in paths.values() for arm in pair.values())
    assert 0 < budget < float("inf")
    for seed, pair in paths.items():
        fixed[seed] = dict.fromkeys(ARMS, 64)
        gg = {arm: _gain(pair[arm]) for arm in ARMS}
        for arm in ARMS:
            gain64[arm][seed] = gg[arm][64]
        candidates = []
        for k in AGES:
            for d in AGES:
                kg, dg = gg["kam"][k], gg["dot"][d]
                distance, pair_gap = max(abs(kg - TARGET), abs(dg - TARGET)), abs(kg - dg)
                if distance <= .004 and pair_gap <= .003:
                    candidates.append((distance, pair_gap, max(k, d), k + d, k, d))
        if candidates:
            *_, k, d = min(candidates)
            acquired[seed] = {"kam": k, "dot": d}
        else:
            acquired[seed] = None
        choice = {}
        for arm in ARMS:
            tt = [pair[arm]["fit_s"][str(i)] for i in AGES]
            assert tt[0] == 0. and all(a < b for a, b in zip(tt, tt[1:]))
            index = max(i for i, t in enumerate(tt) if t <= budget)
            choice[arm] = {"age": AGES[index], "fit_s": tt[index], "budget_fraction": tt[index] / budget}
        compute[seed] = choice
    competent = all(np.mean(list(v.values())) >= .005 and sum(g > 0 for g in v.values()) >= 2 for v in gain64.values())
    return {"age64": fixed, "matched_acquisition": acquired, "matched_fit_time": compute,
            "age64_new_dev_gain": gain64, "age64_dev_competence": bool(competent),
            "matched_acquisition_available": all(x is not None for x in acquired.values()),
            "directional_calibration": {arm: _slopes({s: p[arm] for s, p in paths.items()}) for arm in ARMS},
            "fit_time_budget_s": budget,
            "matched_fit_time_available": all(v["budget_fraction"] >= .9 for p in compute.values() for v in p.values())}


def held_stats(gain, old_wiki, old_code, calibration, *, bootstrap_seed, draws=8192):
    """Keep paired seed/book draws and resample the independent source domains separately."""
    gain, old_wiki, old_code = [np.asarray(x, dtype=np.float64) for x in (gain, old_wiki, old_code)]
    assert all(a.ndim == 3 and a.shape[:2] == (3, 2) and np.isfinite(a).all()
               for a in (gain, old_wiki, old_code))
    assert draws > 0 and draws % 128 == 0
    rng = np.random.default_rng(bootstrap_seed)
    gain_draw, old_draw = [], []
    for _ in range(0, draws, 128):
        seeds = rng.integers(0, 3, (128, 3))
        means = []
        for data in (gain, old_wiki, old_code):
            w = data.shape[2]
            groups = rng.integers(0, w, (128, w))
            # Internal layout is (variables, seeds, independent source groups).
            value = data.transpose(1, 0, 2)[:, seeds[:, :, None], groups[:, None, :]]
            means.append(value.mean((2, 3)).T)
        new, wiki, code = means
        gain_draw.append(new)
        old_draw.append((wiki + code) / 2)
    g = gain.mean(2)
    r = (old_wiki.mean(2) + old_code.mean(2)) / 2
    gg, rr = np.concatenate(gain_draw), np.concatenate(old_draw)
    differential_gain_draw = gg[:, 0] - gg[:, 1]
    differential_gain = g[:, 0] - g[:, 1]
    g90 = np.quantile(differential_gain_draw, (.05, .95)).tolist()
    equivalent = (min(g.mean(0)) >= .010 and -.005 < g90[0] <= g90[1] < .005 and
                  max(abs(differential_gain)) <= .010)
    raw_delta = r[:, 0] - r[:, 1]
    raw95 = np.quantile(rr[:, 0] - rr[:, 1], (.025, .975)).tolist()
    out = {"new_gain_by_seed_arm": g.tolist(), "new_gain_by_arm": g.mean(0).tolist(),
           "old_change_by_seed_arm": r.tolist(), "old_change_by_arm": r.mean(0).tolist(),
           "new_gain_kam_minus_dot": float(differential_gain.mean()),
           "new_gain_kam_minus_dot_90pct": g90, "new_gain_equivalent": bool(equivalent),
           "raw_retention_kam_minus_dot": float(raw_delta.mean()),
           "raw_retention_kam_minus_dot_95pct": raw95,
           "adjusted": None, "matched_gain_retention_effect": False}
    if calibration is not None and all(c["eligible"] for c in calibration):
        beta = np.asarray([c["beta"] for c in calibration])
        lo, hi = np.asarray([c["observed_gain_range"] for c in calibration]).T
        adj = r - (g - TARGET) * beta
        adjusted_draw = rr - (gg - TARGET) * beta
        delta = adj[:, 0] - adj[:, 1]
        point = float(delta.mean())
        ci = np.quantile(adjusted_draw[:, 0] - adjusted_draw[:, 1], (.025, .975)).tolist()
        in_support = bool(((g >= lo) & (g <= hi) & (g >= .005) & (g <= .025)).all())
        agree = int((delta * point > 0).sum())
        qualifies = (equivalent and in_support and abs(point) >= .005 and
                     (ci[0] > 0 or ci[1] < 0) and agree >= 2 and point * raw_delta.mean() > 0)
        out["adjusted"] = {"beta_by_arm": beta.tolist(), "by_seed_kam_minus_dot": delta.tolist(),
                           "kam_minus_dot": point, "kam_minus_dot_95pct": ci,
                           "observed_gain_range_by_arm": np.stack([lo, hi], axis=1).tolist(),
                           "actual_gains_in_calibrated_range": in_support, "seeds_with_same_sign": agree}
        out["matched_gain_retention_effect"] = bool(qualifies)
    return out
