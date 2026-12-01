#!/usr/bin/env python3
"""Test causal compatibility gating for archived Gaussian ridge snapshots."""

import argparse
from pathlib import Path

import numpy as np

import kam_gaussian_archive_matched_blends as matched
import kam_prequential_gaussian_backoff as base

PROTOCOL = "kam-ld12-gaussian-archive-acceptance-v1"
ROOT = Path(__file__).resolve().parents[1]
PRIOR = ROOT / "results/general_benchmarks_evidence_loss/ld-gaussian-matched-blend-manifest.json"
PRIOR_SELECTION = PRIOR.with_name("ld-gaussian-matched-blend-selection.json")
COHORTS = {
    "development": ((982031, 982043, 982049), 512),
    "test": ((982057, 982061, 982063), 1024),
}
CUTOFFS = (2., 4., 6., 8., 10., 12., 16., 24.)
HAZARD = .04
METHODS = ("reset-blend", "ungated-archive-blend", "gated-archive-blend")
EARLY, LATE, OVERALL = matched.STAT_NAMES
GATES = {"return": (EARLY, -matched.MIN_RETURN_BENEFIT),
         "drifting-return": (EARLY, matched.MAX_NOVEL_DRIFT_HARM),
         "novel": (OVERALL, matched.MAX_NOVEL_DRIFT_HARM)}


def cohort(split, scenario, noise):
    seeds, n = COHORTS[split]
    seed = seeds[matched.SCENARIOS.index(scenario)]
    phase_rng, noise_rng = (np.random.default_rng(s) for s in np.random.SeedSequence(seed).spawn(2))
    coeff = phase_rng.standard_normal((n, 4, base.D))
    events = np.column_stack(
        [phase_rng.integers(t, t + base.CHANGE_JITTER, size=n) for t in base.CHANGE_ROOTS]
    )
    events[phase_rng.random(n) < .25] = base.WIDTH
    segment = (events[:, None] <= np.arange(base.WIDTH)[None, :, None]).sum(-1)
    beta = coeff[np.arange(n)[:, None], segment]
    if scenario != "novel":
        row, time = np.nonzero(segment >= 2)
        earlier = coeff[row, segment[row, time] - 2]
        if scenario == "drifting-return":
            age = time - events[row, segment[row, time] - 1]
            first, last = base.DRIFT_ANGLES
            angle = (first + (last - first) * np.minimum(age / base.DRIFT_STEPS, 1.))[:, None]
            earlier = np.cos(angle) * earlier + np.sin(angle) * beta[row, time]
        beta[row, time] = earlier
    x = phase_rng.standard_normal((n, base.WIDTH, base.D)) / base.D**.5
    mean = np.einsum("ntd,ntd->nt", x, beta)
    shape = (n, base.WIDTH)
    eps = noise_rng.standard_normal(shape) if noise == "gaussian" else noise_rng.standard_t(3, size=shape)/np.sqrt(3)
    return x, mean + np.sqrt(base.VARIANCE)*eps, mean, events


def disagreement(history, tail):
    """Precision-normalized ridge-center separation for the selected snapshot and tail."""
    hist_mean, hist_inverse = base.posterior(history)
    tail_mean, tail_inverse = base.posterior(tail)
    delta = hist_mean-tail_mean
    metric = base.VARIANCE*(hist_inverse+tail_inverse)
    direction = np.linalg.solve(metric, delta[..., None])[..., 0]
    score = np.einsum("ni,ni->n", delta, direction)
    assert np.all(np.isfinite(score) & (score >= -1e-12))
    return score


def archive_dispatch(x, y, cutoff):
    n, width = y.shape
    mean, logp = np.empty_like(y), np.empty_like(y)
    alarms = np.zeros_like(y, dtype=bool)
    accepted, active_trace, reintroduced = (np.zeros_like(alarms) for _ in range(3))
    scores = np.full_like(y, np.nan)
    reset, recent, active = (base.prior(n) for _ in range(3))
    window = np.zeros((n, base.STAT_WIDTH))
    active_stats = np.zeros_like(window)
    ring = np.empty((base.WINDOW, n, base.D+1))
    detector, last_alarm = np.zeros(n), np.full(n, -base.WINDOW, dtype=np.int16)
    archive = np.zeros((n, base.CAPACITY, base.STAT_WIDTH))
    archive_evidence = np.empty((n, base.CAPACITY))
    occupied, previous_rejection = (np.zeros((n, base.CAPACITY), dtype=bool) for _ in range(2))
    archive_active = np.zeros(n, dtype=bool)
    next_slot = np.zeros(n, dtype=np.uint8)
    for t in range(width):
        xx, yy = x[:, t], y[:, t]
        reset_proj, recent_proj = base.project(reset, xx), base.project(recent, xx)
        _, reset_logp = base.predict(reset_proj, yy)
        _, recent_logp = base.predict(recent_proj, yy)
        active_proj = base.project(active, xx)
        mean[:, t], logp[:, t] = base.predict(active_proj, yy)
        active_trace[:, t] = archive_active
        base.update(reset, reset_proj, yy)
        base.update(recent, recent_proj, yy)
        base.update(active, active_proj, yy)
        added = base.stats(xx, yy)
        window += added
        active_stats += added
        cell = ring[t%base.WINDOW]
        if t >= base.WINDOW:
            old_x, old_y = cell[:, :base.D], cell[:, base.D]
            base.update(recent, base.project(recent, old_x), old_y, -1.)
            window -= base.stats(old_x, old_y)
        cell[:, :base.D], cell[:, base.D] = xx, yy
        ready = (t+1 >= base.WINDOW) & (t-last_alarm >= base.WINDOW)
        detector = np.where(ready, np.maximum(0., detector+recent_logp-reset_logp-base.PENALTY), 0.)
        hit = np.flatnonzero(detector >= base.THRESHOLD)
        if not len(hit) or t+1 == width:
            continue
        alarms[hit, t+1] = True
        last_alarm[hit], detector[hit] = t, 0.
        tail = window[hit]
        reset[0][hit], reset[1][hit] = base.posterior(tail)
        pool = archive[hit]
        pooled = pool+tail[:, None]
        old_scores = base.evidence(pooled)-np.where(occupied[hit], archive_evidence[hit], 0.)
        old_scores[~occupied[hit]] = -np.inf
        best = old_scores.argmax(1)
        row = np.arange(len(hit))
        candidate = old_scores[row, best] > base.evidence(tail)
        chosen = np.flatnonzero(candidate)
        use = candidate.copy()
        if len(chosen):
            sep = disagreement(pool[chosen, best[chosen]], tail[chosen])
            scores[hit[chosen], t+1] = sep
            use[chosen] = sep <= cutoff
        accepted[hit[use], t+1] = True
        reintroduced[hit[use], t+1] = previous_rejection[hit[use], best[use]]
        denied = candidate & ~use
        previous_rejection[hit[denied], best[denied]] = True
        archive_active[hit] = use
        saved = active_stats[hit]-tail
        assert np.all(saved[:, -1] >= 0.)
        approved = saved[:, -1] >= base.MIN_STORED
        store = hit[approved]
        slot = next_slot[store]
        archive[store, slot] = saved[approved]
        archive_evidence[store, slot] = base.evidence(saved[approved])
        occupied[store, slot] = True
        previous_rejection[store, slot] = False
        next_slot[store] = (slot+1)%base.CAPACITY
        active_stats[hit] = np.where(use[:, None], pooled[row, best], tail)
        active[0][hit], active[1][hit] = base.posterior(active_stats[hit])
    return (mean, logp), {"alarms": alarms, "accepted": accepted, "active": active_trace,
                         "scores": scores, "reintroduced": reintroduced}


def source_pins():
    return {Path(p).name: base.file_hash(Path(p)) for p in (__file__, base.__file__, matched.__file__)}


def freeze(work):
    pre = base.read(PRIOR)
    old = base.read(PRIOR_SELECTION)
    assert pre["protocol"] == old["protocol"] == matched.PROTOCOL
    assert old["selected"]["reset"] == HAZARD and old["manifest_sha256"] == base.file_hash(PRIOR)
    hashes = {split: {matched.identifier(*row): base.pins(cohort(split, *row)) for row in matched.panel_names()}
              for split in COHORTS}
    own = {h for table in hashes.values() for h in table.values()}
    preceding = {h for table in pre["panels"].values() for h in table.values()}
    assert len(own) == 12 and not own & preceding
    work.mkdir(parents=True, exist_ok=True)
    base.write(work/"manifest.json", {
        "protocol": PROTOCOL, "sources": source_pins(), "data_sha256": hashes, "cohorts": COHORTS,
        "prior_matched_manifest_sha256": base.file_hash(PRIOR),
        "prior_matched_selection_sha256": base.file_hash(PRIOR_SELECTION),
        "software": {"numpy": np.__version__}, "common_hazard": HAZARD,
        "cases": {"scenarios": matched.SCENARIOS, "noise": matched.NOISES, "noise_variance": base.VARIANCE,
                  "paired_noise_design": "features, latent coefficients, steps and transition times matched within scenario"},
        "policy": "keep existing argmax Bayesian evidence candidate and accept only when D^2 <= cutoff; never override the original strict evidence advantage",
        "score": "D^2 = (mu_snapshot - mu_tail)^T [sigma^2 (A_snapshot^-1 + A_tail^-1)]^-1 (mu_snapshot - mu_tail)",
        "calibration_scope": "ridge compatibility statistic with empirical development threshold; no p-value or chi-square calibration, including under Student-t noise",
        "retained_slots": "a rejected candidate stays eligible for future alerts until ordinary FIFO replacement; count later admission of the same versioned slot",
        "cutoffs": CUTOFFS,
        "selection": "prefer any cutoff satisfying all point gates over reset blend in every development panel; then maximize mean exact-return early improvement; otherwise minimize largest positive violation and break by exact-return gain, then smaller cutoff",
        "gates": {"point_limits_equal_to_interval_upper_limits_except_exact_return": GATES,
                  "return_also_requires_paired_upper_strictly_below": 0.,
                  "retention_all_panels_upper": base.RETENTION_TOLERANCE},
        "primary": "all registered exact-return, drift, novel and retention thresholds for selected gate versus matched no-archive blend",
        "secondary": "paired gated minus original archive, realized Gaussian-model NLL, actual snapshot use and early-window overlap on original archive path",
        "checks": "all-accept policy must be bitwise equal to prior archive implementation on new inputs; exact finite-prefix invariance through every arm",
        "uncertainty": "10,000 paired bootstrap draws over episodes within panel and metric eligibility group",
    })


def load(work):
    m = work/"manifest.json"
    lock = base.read(m)
    assert lock["protocol"] == PROTOCOL and lock["sources"] == source_pins()
    assert lock["software"]["numpy"] == np.__version__
    assert lock["prior_matched_manifest_sha256"] == base.file_hash(PRIOR)
    assert lock["prior_matched_selection_sha256"] == base.file_hash(PRIOR_SELECTION)
    return lock, base.file_hash(m)


def get(lock, split, label):
    batch = cohort(split, *label)
    assert base.pins(batch) == lock["data_sha256"][split][matched.identifier(*label)]
    return batch


def controls(batch):
    x, y = batch[:2]
    stable = base.stationary(x, y)
    reset, alarms, _ = base.dispatch(x, y, 0)
    return stable, base.blend(stable, reset, HAZARD), alarms


def select(work):
    lock, digest = load(work)
    panels = {}
    for label in matched.panel_names():
        batch = get(lock, "development", label)
        stable, reset, alarms = controls(batch)
        panels[label] = batch, stable, base.metrics(batch, reset[0]), alarms
    grid = []
    for cutoff in CUTOFFS:
        deltas, use, violations, return_deltas = {}, {}, [], []
        for label, (batch, stable, values, alarms) in panels.items():
            adaptive, trace = archive_dispatch(*batch[:2], cutoff)
            assert np.array_equal(trace["alarms"], alarms)
            other = base.metrics(batch, base.blend(stable, adaptive, HAZARD)[0])
            keyed = {k: float((other[k]-values[k]).mean()) for k in matched.STAT_NAMES}
            name = matched.identifier(*label)
            deltas[name] = keyed
            use[name] = int(trace["accepted"].sum())
            metric, bound = GATES[label[0]]
            violations.extend((keyed[metric]-bound, keyed[LATE]-base.RETENTION_TOLERANCE))
            if label[0] == "return":
                return_deltas.append(keyed[EARLY])
        grid.append({"cutoff": cutoff, "eligible": max(violations) <= 0., "max_positive_excess": max(0., *violations),
                     "exact_return_mean_delta": float(np.mean(return_deltas)), "point_delta_vs_reset": deltas,
                     "accepted_snapshots": use})
    best = min(grid, key=lambda r: (r["max_positive_excess"], r["exact_return_mean_delta"], r["cutoff"]))
    base.write(work/"selection.json", {"protocol": PROTOCOL, "manifest_sha256": digest,
                                       "selected_cutoff": best["cutoff"], "selected_met_all_development_gates": best["eligible"],
                                       "deltas_from_development_only": grid})


def prefix_check(x, y, predictions, observed, cutoff):
    n, t = 24, 153
    xx, yy = x[:n, :t].copy(), y[:n, :t].copy()
    stable, reset, alarms = controls((xx, yy))
    adaptive_pairs = [archive_dispatch(xx, yy, c) for c in (np.inf, cutoff)]
    shortened = [reset, *(base.blend(stable, arm, HAZARD) for arm, _ in adaptive_pairs)]
    for actual, short in zip(predictions, shortened, strict=True):
        for a, b in zip(actual, short, strict=True):
            np.testing.assert_array_equal(a[:n, :t], b)
    for trace, (_, short) in zip(observed, adaptive_pairs, strict=True):
        assert np.array_equal(short["alarms"], alarms)
        for name, array in trace.items():
            np.testing.assert_array_equal(array[:n, :t], short[name])


def usage(trace, events):
    index = np.arange(events.shape[0])
    changed = events[:, 0] < base.WIDTH
    sample = index[changed]
    steps = events[changed, 1:, None]+np.arange(32)
    scores = trace["scores"]
    eligible = np.isfinite(scores)
    early_scores = scores[sample[:, None, None], steps].ravel()
    early_scores = early_scores[np.isfinite(early_scores)]
    accepted = trace["accepted"]
    return {"alarms": int(trace["alarms"].sum()), "candidate_positive_evidence": int(eligible.sum()),
            "accepted": int(accepted.sum()), "denied": int((eligible & ~accepted).sum()),
            "reintroduced_previously_denied_same_slot_version": int(trace["reintroduced"].sum()),
            "active_snapshot_fraction_of_all_predictions": float(trace["active"].mean()),
            "later_change_windows_eligible": int(len(early_scores)),
            "later_change_windows_accepted": int(accepted[sample[:, None, None], steps].sum()),
            "later_change_windows_active_fraction": float(trace["active"][sample[:, None, None], steps].mean()),
            "later_change_windows_candidate_score_quantiles": None if not len(early_scores) else
                np.quantile(early_scores, [.1, .25, .5, .75, .9]).tolist()}


def evaluate(batch, label, cutoff, rng):
    stable, reset, alarms = controls(batch)
    original, original_alarms, original_acceptance = base.dispatch(*batch[:2], base.CAPACITY)
    ungated, u_trace = archive_dispatch(*batch[:2], np.inf)
    gate, g_trace = archive_dispatch(*batch[:2], cutoff)
    for old, replay in zip(original, ungated, strict=True):
        np.testing.assert_array_equal(old, replay)
    for got in (u_trace["alarms"], g_trace["alarms"], original_alarms):
        np.testing.assert_array_equal(got, alarms)
    np.testing.assert_array_equal(original_acceptance, u_trace["accepted"])
    assert not u_trace["reintroduced"].any() and not (g_trace["accepted"] & ~alarms).any()
    arms = (reset, base.blend(stable, ungated, HAZARD), base.blend(stable, gate, HAZARD))
    prefix_check(*batch[:2], arms, (u_trace, g_trace), cutoff)
    all_scores = [base.metrics(batch, q[0]) for q in arms]
    values = {name: {k: item[k].tolist() for k in matched.STAT_NAMES}
              for name, item in zip(METHODS, all_scores, strict=True)}
    comparisons = {(a, b): {k: base.paired(all_scores[a][k]-all_scores[b][k], rng) for k in matched.STAT_NAMES}
                   for a, b in ((1, 0), (2, 0), (2, 1))}
    metric, bound = GATES[label[0]]
    decisions = {}
    for arm in (1, 2):
        receipt = comparisons[arm, 0]
        focus = receipt[metric]
        if label[0] == "return":
            gate_pass = focus["delta"] <= bound and focus["interval"][1] < 0
        else:
            gate_pass = focus["interval"][1] <= bound
        decisions[METHODS[arm]] = {"case": gate_pass, "retention": receipt[LATE]["interval"][1] <= base.RETENTION_TOLERANCE}
    return ({"per_episode_MSE": values}, {
        "means": {name: {k: float(row[k].mean()) for k in matched.STAT_NAMES}
                  for name, row in zip(METHODS, all_scores, strict=True)},
        "contrasts": {f"{METHODS[a]}_minus_{METHODS[b]}": row for (a,b), row in comparisons.items()},
        "decisions": decisions, "gaussian_model_nll_diagnostic": {name: float(-arm[1].mean()) for name, arm in zip(METHODS, arms, strict=True)},
        "snapshot_use": {METHODS[1]: usage(u_trace, batch[3]), METHODS[2]: usage(g_trace, batch[3])},
        "all_accept_prior_parity": True, "prefix_invariance": True,
    })


def test(work):
    lock, digest = load(work)
    path = work/"selection.json"
    selection = base.read(path)
    assert selection["protocol"] == PROTOCOL and selection["manifest_sha256"] == digest
    select_sha = base.file_hash(path)
    cutoff = selection["selected_cutoff"]
    assert cutoff in CUTOFFS
    outcome, raw = {}, {}
    for j, label in enumerate(matched.panel_names()):
        name = matched.identifier(*label)
        body, outcome[name] = evaluate(get(lock, "test", label), label, cutoff, np.random.default_rng(982099+j))
        destination = work/f"ld-gaussian-archive-acceptance-{name}.json"
        base.write(destination, {"protocol": PROTOCOL, "manifest_sha256": digest, "selection_sha256": select_sha,
                                 "panel": label, **body})
        raw[destination.stem] = base.file_hash(destination)
    base.write(work/"summary.json", {
        "protocol": PROTOCOL, "manifest_sha256": digest, "selection_sha256": select_sha, "raw_sha256": raw,
        "selected_cutoff": cutoff, "development_joint_gate": selection["selected_met_all_development_gates"],
        "matched_hazard": HAZARD, "outcomes": outcome,
        "all_registered_gates_passed": {a: all(all(o["decisions"][a].values()) for o in outcome.values()) for a in METHODS[1:]},
    })


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("freeze", "select", "test"))
    parser.add_argument("work", type=Path)
    args = parser.parse_args()
    {"freeze": freeze, "select": select, "test": test}[args.phase](args.work)
