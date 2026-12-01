#!/usr/bin/env python3
"""Replicate causal stationary/archive backoff on four-feature Gaussian regression."""

import argparse
from hashlib import sha256
import json
from pathlib import Path
import platform
from statistics import median
from time import perf_counter

import numpy as np

PROTOCOL = "kam-ld12-gaussian-regression-archive-backoff-v1"
D, WIDTH, WINDOW, CAPACITY = 4, 288, 14, 4
VARIANCE = .3025
RIDGE = VARIANCE
THRESHOLD, PENALTY, MIN_STORED = 7., .10, 24
EARLY_TOLERANCE, RETENTION_TOLERANCE, NOVEL_GAIN = .03, .015, .02
HAZARDS = (0., .0025, .01, .04, .16, .4)
COHORTS = {
    "dev-return": (962011, 512, "return"),
    "dev-drifting-return": (962021, 512, "drifting-return"),
    "dev-novel": (962023, 512, "novel"),
    "return": (962033, 1024, "return"),
    "drifting-return": (962047, 1024, "drifting-return"),
    "novel": (962053, 1024, "novel"),
}
CHANGE_ROOTS = (59, 125, 191)
CHANGE_JITTER = 12
DRIFT_ANGLES = (.20, .55)
DRIFT_STEPS = 28
DEV = tuple(COHORTS)[:3]
TEST = tuple(COHORTS)[3:]
G_END, B_END = D*D, D*D+D
STAT_WIDTH = B_END+2
LOG_NORMALIZER = np.log(2*np.pi*VARIANCE)
IDENTITY = np.eye(D)


def file_hash(path):
    return sha256(path.read_bytes()).hexdigest()


def write(path, data):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, sort_keys=True, separators=(",", ":"), allow_nan=False)+"\n")
    tmp.replace(path)


def read(path):
    return json.loads(path.read_text())


def data(name):
    seed, n, kind = COHORTS[name]
    rng = np.random.default_rng(seed)
    theta = rng.standard_normal((n, 4, D))
    events = np.column_stack([rng.integers(t, t+CHANGE_JITTER, size=n) for t in CHANGE_ROOTS])
    events[rng.random(n)<.25] = WIDTH
    schedule = (events[:, None] <= np.arange(WIDTH)[None, :, None]).sum(-1)
    coefficients = theta[np.arange(n)[:, None], schedule]
    if kind != "novel":
        row, time = np.nonzero(schedule>=2)
        old = theta[row, schedule[row, time]-2]
        if kind == "drifting-return":
            age = time-events[row, schedule[row, time]-1]
            first, last = DRIFT_ANGLES
            angle = first+(last-first)*np.minimum(age/DRIFT_STEPS, 1.)
            old = np.cos(angle[:, None])*old+np.sin(angle[:, None])*coefficients[row, time]
        coefficients[row, time] = old
    x = rng.standard_normal((n, WIDTH, D))/D**.5
    truth = np.einsum("ntd,ntd->nt", x, coefficients)
    y = truth + VARIANCE**.5*rng.standard_normal((n, WIDTH))
    return x, y, truth, events


def pins(batch):
    h = sha256()
    for arr in batch:
        h.update(str(arr.shape).encode())
        h.update(arr.astype(arr.dtype.newbyteorder("<"), copy=False).tobytes())
    return h.hexdigest()


def stats(x, y):
    out = np.empty((len(x), STAT_WIDTH))
    out[:, :G_END] = (x[:, :, None]*x[:, None, :]).reshape(len(x), G_END)
    out[:, G_END:B_END] = x*y[:, None]
    out[:, B_END] = y*y
    out[:, -1] = 1.
    return out


def prior(n):
    return np.zeros((n, D)), np.tile(IDENTITY/RIDGE, (n, 1, 1))


def precision(st):
    return st[..., :G_END].reshape(*st.shape[:-1], D, D)+RIDGE*IDENTITY


def posterior(st):
    matrix = precision(st)
    inverse = np.linalg.inv(matrix)
    mean = np.einsum("...ij,...j->...i", inverse, st[..., G_END:B_END])
    return mean, inverse


def evidence(st):
    """Log likelihood of sufficient statistics integrated under the common Gaussian prior."""
    a = precision(st)
    b = st[..., G_END:B_END]
    mu = np.linalg.solve(a, b[..., None])[..., 0]
    sign, det = np.linalg.slogdet(a)
    assert np.all(sign == 1)
    residual = st[..., B_END] - np.einsum("...i,...i->...", b, mu)
    return .5*(D*np.log(RIDGE)-det-st[..., -1]*LOG_NORMALIZER-residual/VARIANCE)


def project(state, x):
    mean, inverse = state
    direction = np.einsum("nij,nj->ni", inverse, x)
    return np.einsum("ni,ni->n", mean, x), np.einsum("ni,ni->n", x, direction), direction


def predict(projected, y):
    mu, leverage, _ = projected
    factor = 1.+leverage
    return mu, -.5*(LOG_NORMALIZER+np.log(factor)+(y-mu)**2/(VARIANCE*factor))


def update(state, projected, y, weight=1.):
    mu, leverage, v = projected
    gain = v*(weight/(1.+weight*leverage))[:, None]
    state[0][:] += gain*(y-mu)[:, None]
    state[1][:] -= gain[:, :, None]*v[:, None, :]


def stationary(x, y):
    state = prior(len(x))
    mean, logp = np.empty_like(y), np.empty_like(y)
    for t in range(x.shape[1]):
        scored = project(state, x[:, t])
        mean[:, t], logp[:, t] = predict(scored, y[:, t])
        update(state, scored, y[:, t])
    return mean, logp


def dispatch(x, y, capacity):
    n, width = y.shape
    mean, logp = np.empty_like(y), np.empty_like(y)
    alarms, reused = np.zeros_like(y, dtype=bool), np.zeros_like(y, dtype=bool)
    reset, recent = prior(n), prior(n)
    window = np.zeros((n, STAT_WIDTH))
    ring = np.empty((WINDOW, n, D+1))
    detector = np.zeros(n)
    last_alarm = np.full(n, -WINDOW, dtype=np.int16)
    if capacity:
        active = prior(n)
        active_stats = np.zeros_like(window)
        archive = np.zeros((n, capacity, STAT_WIDTH))
        archive_evidence = np.empty((n, capacity))
        occupied = np.zeros((n, capacity), dtype=bool)
        next_slot = np.zeros(n, dtype=np.uint8)
    else:
        active = reset
    for t in range(width):
        xx, yy = x[:, t], y[:, t]
        reset_proj, recent_proj = project(reset, xx), project(recent, xx)
        _, reset_logp = predict(reset_proj, yy)
        _, recent_logp = predict(recent_proj, yy)
        active_proj = project(active, xx) if capacity else reset_proj
        mean[:, t], logp[:, t] = predict(active_proj, yy)
        update(reset, reset_proj, yy)
        update(recent, recent_proj, yy)
        added = stats(xx, yy)
        if capacity:
            update(active, active_proj, yy)
            active_stats += added
        window += added
        cell = ring[t%WINDOW]
        if t >= WINDOW:
            old_x, old_y = cell[:, :D], cell[:, D]
            update(recent, project(recent, old_x), old_y, -1.)
            window -= stats(old_x, old_y)
        cell[:, :D], cell[:, D] = xx, yy
        ready = (t+1 >= WINDOW) & (t-last_alarm >= WINDOW)
        detector = np.where(ready, np.maximum(0., detector+recent_logp-reset_logp-PENALTY), 0.)
        hit = np.flatnonzero(detector>=THRESHOLD)
        if not len(hit) or t+1 == width:
            continue
        alarms[hit, t+1] = True
        last_alarm[hit], detector[hit] = t, 0.
        tail = window[hit]
        reset[0][hit], reset[1][hit] = posterior(tail)
        if capacity:
            pool = archive[hit]
            pooled = pool+tail[:, None]
            old_scores = evidence(pooled)-np.where(occupied[hit], archive_evidence[hit], 0.)
            old_scores[~occupied[hit]] = -np.inf
            best = old_scores.argmax(1)
            row = np.arange(len(hit))
            use = old_scores[row, best]>evidence(tail)
            reused[hit[use], t+1] = True
            saved = active_stats[hit]-tail
            assert np.all(saved[:, -1]>=0.)
            approved = saved[:, -1]>=MIN_STORED
            store = hit[approved]
            slot = next_slot[store]
            archive[store, slot] = saved[approved]
            archive_evidence[store, slot] = evidence(saved[approved])
            occupied[store, slot] = True
            next_slot[store] = (slot+1)%capacity
            active_stats[hit] = np.where(use[:, None], pooled[row, best], tail)
            active[0][hit], active[1][hit] = posterior(active_stats[hit])
    return (mean, logp), alarms, reused


def blend(stable, archive, hazard):
    s, ls = stable
    a, la = archive
    mean, logp = np.empty_like(s), np.empty_like(s)
    log_odds = np.zeros(len(s))
    for t in range(s.shape[1]):
        log_a = -np.logaddexp(0., -log_odds)
        log_s = -np.logaddexp(0., log_odds)
        if hazard:
            common = np.log(hazard*.5)
            log_a = np.logaddexp(np.log1p(-hazard)+log_a, common)
            log_s = np.logaddexp(np.log1p(-hazard)+log_s, common)
        mean[:, t] = np.exp(log_s)*s[:, t]+np.exp(log_a)*a[:, t]
        logp[:, t] = np.logaddexp(log_s+ls[:, t], log_a+la[:, t])
        log_odds = log_a-log_s+la[:, t]-ls[:, t]
    return mean, logp


def metrics(batch, forecast):
    _, _, truth, events = batch
    error = (forecast-truth)**2
    retained = events[:, 0] == WIDTH
    row = np.flatnonzero(~retained)
    after = events[row, :, None]+np.arange(32)
    event_scores = error[row[:, None, None], after].mean(-1)
    return {"overall_mean_mse": error.mean(1), "early_first_mean_mse": event_scores[:, 0],
            "early_later_mean_mse": event_scores[:, 1:].mean(1), "late_retained_mean_mse": error[retained, -64:].mean(1)}


def paired(delta, rng):
    draws = np.concatenate([delta[rng.integers(len(delta), size=(500, len(delta)))].mean(1) for _ in range(20)])
    return {"delta": float(delta.mean()), "interval": np.quantile(draws, [.025, .975]).tolist()}


def algebra_checks():
    x, y, _, _ = data(DEV[0])
    x, y = x[:24], y[:24]
    station = stationary(x, y)
    full = sum(stats(x[:, t], y[:, t]) for t in range(WIDTH))
    np.testing.assert_allclose(station[1].sum(1), evidence(full), rtol=0, atol=2e-10)
    recent = prior(len(x))
    max_state_error = 0.
    for t in range(WIDTH):
        update(recent, project(recent, x[:, t]), y[:, t])
        if t >= WINDOW:
            update(recent, project(recent, x[:, t-WINDOW]), y[:, t-WINDOW], -1.)
        if t in (WINDOW-1, 83, 161, WIDTH-1):
            ref = sum(stats(x[:, i], y[:, i]) for i in range(t-WINDOW+1, t+1))
            checked = posterior(ref)
            max_state_error = max(max_state_error, *(float(np.max(np.abs(a-b))) for a,b in zip(recent, checked, strict=True)))
    assert max_state_error <= 2e-10
    archive, alarms, reused = dispatch(x, y, CAPACITY)
    assert np.array_equal(alarms, dispatch(x, y, 0)[1]) and not np.any(reused&~alarms)
    mixed = blend(station, archive, 0.)[1].sum(1)
    s, a = station[1].sum(1), archive[1].sum(1)
    np.testing.assert_allclose(mixed, np.logaddexp(s, a)-np.log(2.), rtol=0, atol=2e-10)
    return {"stationary_gaussian_evidence_identity": True, "sliding_ridge_max_absolute_error": max_state_error,
            "no_share_gaussian_likelihood_path_identity": True, "shared_alarm_path": True}


def freeze(work):
    checks = algebra_checks()
    hashes = {n: pins(data(n)) for n in COHORTS}
    assert len(set(hashes.values())) == len(COHORTS)
    work.mkdir(parents=True, exist_ok=True)
    write(work/"manifest.json", {
        "protocol": PROTOCOL, "source_sha256": file_hash(Path(__file__)), "cohorts": COHORTS,
        "data_sha256": hashes, "development": DEV, "test": TEST, "features": D, "steps": WIDTH,
        "generator": {"feature": "iid Gaussian with covariance I/d", "coefficient": "Gaussian unit covariance",
                      "events": CHANGE_ROOTS, "change_jitter": CHANGE_JITTER, "retained_probability": .25,
                      "drift_angles_radians": DRIFT_ANGLES, "drift_transition_steps": DRIFT_STEPS,
                      "known_observation_variance": VARIANCE},
        "predictor": {"ridge": RIDGE, "window": WINDOW, "archive_capacity": CAPACITY, "penalty_nats": PENALTY,
                      "alarm_threshold_nats": THRESHOLD, "archive_minimum_samples": MIN_STORED,
                      "detector": "shared predictive log-likelihood CUSUM recent minus reset expert, with one-window cooldown",
                      "archival": "FIFO; score tail by exact log marginal increment, beating fresh prior at strict zero margin; score old slots before writing new snapshot; add winning disjoint statistics to tail",
                      "blend": "equal-prior cumulative Gaussian likelihood log odds, fixed-share shrinks weights toward one half before each prediction"},
        "hazard_grid": HAZARDS, "fallback": "stationary if no development hazard is eligible",
        "development_selection": "minimum mean overall conditional-mean MSE across development cohorts with both early return mean constraints and all late retained mean constraints",
        "test_gates": {"early_return_paired_upper_bound": EARLY_TOLERANCE,
                       "late_retained_paired_upper_bound": RETENTION_TOLERANCE,
                       "novel_minimum_overall_gain": NOVEL_GAIN, "novel_paired_upper_bound_strictly_below": 0.},
        "uncertainty": "10,000 percentile bootstrap draws over paired independent episodes",
        "runtime_scope": "single-process stage time, includes traces and persistent state allocations, excludes data generation and scoring",
        "algebra_checks": checks,
    })


def locked(work):
    f = work/"manifest.json"
    lock = read(f)
    assert lock["protocol"] == PROTOCOL and lock["source_sha256"] == file_hash(Path(__file__))
    return f, lock


def get(label, lock):
    batch = data(label)
    assert pins(batch) == lock["data_sha256"][label]
    return batch


def select(work):
    f, lock = locked(work)
    panels = {}
    for label in DEV:
        batch = get(label, lock)
        s, a = stationary(*batch[:2]), dispatch(*batch[:2], CAPACITY)[0]
        panels[label] = batch, s, a, metrics(batch, s[0])
    cells = []
    for rate in HAZARDS:
        deltas = {}
        for label, (batch, s, a, base) in panels.items():
            observed = metrics(batch, blend(s, a, rate)[0])
            deltas[label] = {k: float((v-base[k]).mean()) for k, v in observed.items()}
        eligible = (all(deltas[n]["early_later_mean_mse"]<=EARLY_TOLERANCE for n in DEV[:2])
                    and all(row["late_retained_mean_mse"]<=RETENTION_TOLERANCE for row in deltas.values()))
        cells.append({"hazard": rate, "eligible": eligible, "deltas": deltas,
                      "objective": float(np.mean([m["overall_mean_mse"] for m in deltas.values()]))})
    best = min((r for r in cells if r["eligible"]), key=lambda r: r["objective"], default=None)
    write(work/"selection.json", {"protocol": PROTOCOL, "manifest_sha256": file_hash(f), "cells": cells,
                                  "selected_hazard": None if best is None else best["hazard"]})


def check_prefix(x, y, forecasts, alarms, reused, rate):
    n, t = 24, 152
    xx, yy = x[:n].copy(), y[:n].copy()
    xx[:, t+1:] *= -1.
    yy[:, t:] += .71
    station = stationary(xx, yy)
    resets, expected_alarms, _ = dispatch(xx, yy, 0)
    archive, archive_alarms, expected_reused = dispatch(xx, yy, CAPACITY)
    mixed = station if rate is None else blend(station, archive, rate)
    for before, after in zip(forecasts, (station, resets, archive, mixed), strict=True):
        assert np.array_equal(before[0][:n, :t+1], after[0][:, :t+1])
        assert np.array_equal(before[1][:n, :t], after[1][:, :t])
    assert np.array_equal(expected_alarms, archive_alarms)
    assert np.array_equal(alarms[:n, :t+1], archive_alarms[:, :t+1])
    assert np.array_equal(reused[:n, :t+1], expected_reused[:, :t+1])


def cost(function):
    samples = []
    for _ in range(3):
        start = perf_counter()
        function()
        samples.append(perf_counter()-start)
    return {"samples_seconds": samples, "median_seconds": median(samples)}


def state_bytes():
    posterior_bytes = (D*D+D)*8
    statistic_bytes = STAT_WIDTH*8
    reset_parts = {"reset_and_recent_posterior": 2*posterior_bytes, "recent_sufficient_statistics": statistic_bytes,
                   "feature_label_ring": WINDOW*(D+1)*8, "cusum_and_last_alarm": 8+2}
    archive_parts = {"active_archive_posterior": posterior_bytes, "active_archive_sufficient_statistics": statistic_bytes,
                     "stored_sufficient_statistics": CAPACITY*statistic_bytes, "cached_evidence_and_occupancy": CAPACITY*(8+1),
                     "next_FIFO_slot": 1}
    reset = sum(reset_parts.values())
    archive = reset+sum(archive_parts.values())
    return {"persistent_bytes_per_episode": {"stationary": posterior_bytes, "same-reset": reset, "archive": archive,
                                              "blend": archive+posterior_bytes+8},
            "archive_four_snapshot_bytes": CAPACITY*statistic_bytes, "one_snapshot_bytes": statistic_bytes,
            "snapshot_layout": "four-by-four full covariance, four cross-products, squared-response sum, sample count; FP64",
            "common_reset_components": reset_parts, "archive_extra_components": archive_parts,
            "scope": "persistent ndarray payload for forecast state; traces, temporary workspaces and interpreter overhead excluded"}


def test(work):
    mf, lock = locked(work)
    sf = work/"selection.json"
    selection = read(sf)
    assert selection["protocol"] == PROTOCOL and selection["manifest_sha256"] == file_hash(mf)
    rate = selection["selected_hazard"]
    result = {}
    for j, label in enumerate(TEST):
        batch = get(label, lock)
        x, y = batch[:2]
        station = stationary(x, y)
        reset, same_alarms, _ = dispatch(x, y, 0)
        archive, alarms, reused = dispatch(x, y, CAPACITY)
        mixed = station if rate is None else blend(station, archive, rate)
        assert np.array_equal(same_alarms, alarms) and not np.any(reused&~alarms)
        check_prefix(x, y, (station, reset, archive, mixed), alarms, reused, rate)
        rows = {"stationary": station, "same-reset": reset, "archive": archive, "blend": mixed}
        values = {k: metrics(batch, r[0]) for k, r in rows.items()}
        rng = np.random.default_rng(962081+j)
        compared = {arm: {k: paired(v-values["stationary"][k], rng) for k, v in row.items()}
                    for arm, row in values.items() if arm!="stationary"}
        retained = batch[3][:, 0] == WIDTH
        result[label] = {
            "means": {a: {k: float(v.mean()) for k, v in row.items()} for a, row in values.items()},
            "versus_stationary": compared,
            "archive_versus_same_reset": {k: paired(v-values["same-reset"][k], rng) for k, v in values["archive"].items()},
            "realized_gaussian_forecast_nll_diagnostic": {a: float(-r[1].mean()) for a, r in rows.items()},
            "counts": {"retained": int(retained.sum()), "changed": int((~retained).sum()), "alarms": int(alarms.sum()),
                       "stored_state_reuses": int(reused.sum()), "retained_alarms": int(alarms[retained].sum())},
            "runtime": {"stationary": cost(lambda: stationary(x, y)), "same_reset_with_detector": cost(lambda: dispatch(x, y, 0)),
                        "archive_with_same_detector": cost(lambda: dispatch(x, y, CAPACITY)),
                        "blend_precomputed_only": None if rate is None else cost(lambda: blend(station, archive, rate))},
        }
    effects = {k: r["versus_stationary"]["blend"] for k, r in result.items()}
    early = all(effects[name]["early_later_mean_mse"]["interval"][1]<=EARLY_TOLERANCE for name in TEST[:2])
    retention = all(r["late_retained_mean_mse"]["interval"][1]<=RETENTION_TOLERANCE for r in effects.values())
    novel = effects["novel"]["overall_mean_mse"]
    gain = novel["delta"]<=-NOVEL_GAIN and novel["interval"][1]<0.
    write(work/"result.json", {
        "protocol": PROTOCOL, "manifest_sha256": file_hash(mf), "selection_sha256": file_hash(sf), "hazard": rate,
        "continuous_synthetic_conditional_mean_mse": result, "shared_alarm_path": True, "prefix_invariance": True,
        "gate_passed": {"early_return": early, "late_retained": retention, "novel_overall": gain, "all": early and retention and gain},
        "storage": state_bytes(), "timing_platform": {"machine": platform.machine(), "system": platform.system(),
                                                       "numpy": np.__version__, "python": platform.python_version()},
    })


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("phase", choices=("freeze", "select", "test"))
    cli.add_argument("work", type=Path)
    args = cli.parse_args()
    {"freeze": freeze, "select": select, "test": test}[args.phase](args.work)
