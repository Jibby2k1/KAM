#!/usr/bin/env python3
"""Isolate archived snapshots under a shared Gaussian predictive mixture."""

import argparse
from pathlib import Path

import numpy as np

import kam_prequential_gaussian_backoff as base


PROTOCOL = "kam-ld12-gaussian-archive-matched-blends-v1"
SCENARIOS = ("return", "drifting-return", "novel")
NOISES = ("gaussian", "student-t3")
COHORTS = {
    "development": ((977011, 977017, 977023), 512),
    "test": ((977041, 977047, 977053), 1024),
}
EARLY, LATE, OVERALL = "early_later_mean_mse", "late_retained_mean_mse", "overall_mean_mse"
MIN_RETURN_BENEFIT, MAX_NOVEL_DRIFT_HARM = 0.01, 0.015
STAT_NAMES = (EARLY, LATE, OVERALL)
METHODS = (
    "stationary", "same-reset", "archive", "reset-blend",
    "archive-blend-matched", "archive-blend-tuned",
)


def cohort(split, scenario, noise):
    seeds, n = COHORTS[split]
    seed = seeds[SCENARIOS.index(scenario)]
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
            t = time - events[row, segment[row, time] - 1]
            first, last = base.DRIFT_ANGLES
            angle = (first + (last - first) * np.minimum(t / base.DRIFT_STEPS, 1.))[:, None]
            earlier = np.cos(angle) * earlier + np.sin(angle) * beta[row, time]
        beta[row, time] = earlier
    x = phase_rng.standard_normal((n, base.WIDTH, base.D)) / base.D**.5
    mean = np.einsum("ntd,ntd->nt", x, beta)
    shape = (n, base.WIDTH)
    noise_array = (
        noise_rng.standard_normal(shape) if noise == "gaussian"
        else noise_rng.standard_t(3, size=shape) / np.sqrt(3)
    )
    return x, mean + np.sqrt(base.VARIANCE) * noise_array, mean, events


def panel_names():
    return [(scenario, noise) for scenario in SCENARIOS for noise in NOISES]


def identifier(scenario, noise):
    return f"{scenario}-{noise}"


def pins():
    return {Path(p).name: base.file_hash(Path(p)) for p in (__file__, base.__file__)}


def freeze(work):
    work.mkdir(parents=True, exist_ok=True)
    lock = {
        "protocol": PROTOCOL,
        "sources": pins(),
        "seeds_and_counts": COHORTS,
        "panels": {
            split: {identifier(*row): base.pins(cohort(split, *row)) for row in panel_names()}
            for split in COHORTS
        },
        "treatment": "the fourth predictor has zero snapshots and the fifth has four, with identical alarms and mixture hazard",
        "cases": {"switch_types": SCENARIOS, "noise": NOISES, "variance": base.VARIANCE,
                  "independent_noise_shape": "Gaussian or Student t(3), scaled to identical population variance",
                  "noise_pairing": "same latent coefficients, feature paths and change times within split and scenario"},
        "hazard_grid": base.HAZARDS,
        "selection": "for each mixer, lowest mean overall development conditional-mean MSE across all six dev panels, with all late retention mean deltas at most 0.015 over stationary",
        "selection_fallback": "use stationary if the reset mixer has no eligible hazard; at any fixed hazard compare both archive counts using that hazard",
        "primary": {
            "contrast": "archive-blend-matched minus reset-blend, using reset development hazard for both",
            "return": "early MSE point change <= -0.01 and CI upper < 0 in each noise distribution",
            "drifting_return": "early MSE CI upper <= 0.015 in both noise distributions",
            "novel": "overall MSE CI upper <= 0.015 in both noise distributions",
            "late_retention": "late unchanged-episode MSE CI upper <= 0.015 across all six panels",
        },
        "uncertainty": "10,000 paired episode bootstrap draws, within each panel and metric eligibility group",
    }
    base.write(work / "manifest.json", lock)


def load(work):
    path = work / "manifest.json"
    lock = base.read(path)
    assert lock["protocol"] == PROTOCOL and lock["sources"] == pins()
    return lock, base.file_hash(path)


def get(lock, split, row):
    batch = cohort(split, *row)
    assert base.pins(batch) == lock["panels"][split][identifier(*row)]
    return batch


def components(batch):
    x, y = batch[:2]
    stable = base.stationary(x, y)
    reset, reset_alarm, _ = base.dispatch(x, y, 0)
    archive, alarm, reuses = base.dispatch(x, y, base.CAPACITY)
    assert np.array_equal(reset_alarm, alarm) and not np.any(reuses & ~alarm)
    return stable, reset, archive, alarm, reuses


def mix(stable, adaptive, hazard):
    return stable if hazard is None else base.blend(stable, adaptive, hazard)


def select(work):
    lock, digest = load(work)
    panels = [(batch, components(batch)) for row in panel_names()
              for batch in (get(lock, "development", row),)]
    chosen, grid = {}, {}
    for name, index in (("reset", 1), ("archive", 2)):
        rows = []
        for hazard in base.HAZARDS:
            evaluated = []
            for batch, predictions in panels:
                stable = predictions[0]
                out = base.metrics(batch, mix(stable, predictions[index], hazard)[0])
                stable_late = base.metrics(batch, stable[0])[LATE]
                evaluated.append((float(out[OVERALL].mean()), float((out[LATE] - stable_late).mean())))
            rows.append({"hazard": hazard,
                         "panel_mean_mse": [q[0] for q in evaluated],
                         "panel_late_excess_mse": [q[1] for q in evaluated],
                         "macro_mean_mse": float(np.mean([q[0] for q in evaluated])),
                         "eligible": all(q[1] <= base.RETENTION_TOLERANCE for q in evaluated)})
        best = min((r for r in rows if r["eligible"]), default=None,
                   key=lambda r: (r["macro_mean_mse"], r["hazard"]))
        chosen[name] = None if best is None else best["hazard"]
        grid[name] = rows
    base.write(work / "selection.json", {"protocol": PROTOCOL, "manifest_sha256": digest,
                                         "selected": chosen, "panel_order": panel_names(), "grid": grid})


def check_prefix(x, y, predictions, h_reset, h_archive, alarm, reuses):
    length = 109
    stable, reset, archive, early_alarm, early_reuse = components((x[:24, :length], y[:24, :length]))
    truncated = (stable, reset, archive, mix(stable, reset, h_reset),
                 mix(stable, archive, h_reset), mix(stable, archive, h_archive))
    for old, new in zip(predictions, truncated, strict=True):
        for trace, prefix in zip(old, new, strict=True):
            np.testing.assert_allclose(trace[:24, :length], prefix, rtol=0, atol=1e-12)
    assert np.array_equal(early_alarm, alarm[:24, :length])
    assert np.array_equal(early_reuse, reuses[:24, :length])


def evaluate_panel(batch, h_reset, h_archive):
    stable, reset, archive, alarm, reuses = components(batch)
    predictions = (stable, reset, archive, mix(stable, reset, h_reset),
                   mix(stable, archive, h_reset), mix(stable, archive, h_archive))
    check_prefix(*batch[:2], predictions, h_reset, h_archive, alarm, reuses)
    values = {m: base.metrics(batch, out[0]) for m, out in zip(METHODS, predictions, strict=True)}
    return {"metrics": {m: {k: v[k].tolist() for k in STAT_NAMES} for m, v in values.items()},
            "gaussian_model_nll": {m: -float(out[1].mean())
                                   for m, out in zip(METHODS, predictions, strict=True)},
            "alarms": int(alarm.sum()), "reuses": int(reuses.sum()), "causal_prefix_check": True}


def summarize(label, result, rng):
    observations = result["metrics"]
    values = {method: {k: np.asarray(obs) for k, obs in row.items()} for method, row in observations.items()}
    comparisons = (("archive-blend-matched", "reset-blend"), ("archive-blend-tuned", "reset-blend"),
                   ("reset-blend", "stationary"), ("archive-blend-matched", "stationary"))
    scenario = label[0]
    estimates = {
        f"{arm}_minus_{control}": {metric: base.paired(values[arm][metric]-values[control][metric], rng)
                                   for metric in STAT_NAMES}
        for arm, control in comparisons
    }
    contrast = estimates["archive-blend-matched_minus_reset-blend"]
    if scenario == "return":
        case_gate = contrast[EARLY]["delta"] <= -MIN_RETURN_BENEFIT and contrast[EARLY]["interval"][1] < 0
    else:
        metric = EARLY if scenario == "drifting-return" else OVERALL
        case_gate = contrast[metric]["interval"][1] <= MAX_NOVEL_DRIFT_HARM
    return {
        "means": {arm: {k: float(v.mean()) for k, v in row.items()} for arm, row in values.items()},
        "contrasts": estimates, "case_gate": case_gate,
        "late_retention_gate": contrast[LATE]["interval"][1] <= base.RETENTION_TOLERANCE,
        **{k: v for k, v in result.items() if k != "metrics"},
    }


def test(work):
    lock, digest = load(work)
    path = work / "selection.json"
    selection = base.read(path)
    assert selection["protocol"] == PROTOCOL and selection["manifest_sha256"] == digest
    selection_hash = base.file_hash(path)
    h_reset, h_archive = (selection["selected"][a] for a in ("reset", "archive"))
    outcomes, raw = {}, {}
    for n, label in enumerate(panel_names()):
        filename = f"ld-gaussian-matched-blend-{identifier(*label)}"
        receipt = work / f"{filename}.json"
        panel = evaluate_panel(get(lock, "test", label), h_reset, h_archive)
        base.write(receipt, {"protocol": PROTOCOL, "manifest_sha256": digest, "selection_sha256": selection_hash,
                             "panel": label, **panel})
        raw[filename] = base.file_hash(receipt)
        outcomes[identifier(*label)] = summarize(label, panel, np.random.default_rng(977081+n))
    base.write(work / "summary.json", {
        "protocol": PROTOCOL, "manifest_sha256": digest, "selection_sha256": selection_hash, "raw_sha256": raw,
        "hazards": selection["selected"], "outcomes": outcomes,
        "all_registered_gates_passed": all(r["case_gate"] and r["late_retention_gate"] for r in outcomes.values()),
        "state_allocation": base.state_bytes(),
    })


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("freeze", "select", "test"))
    parser.add_argument("work", type=Path)
    args = parser.parse_args()
    {"freeze": freeze, "select": select, "test": test}[args.phase](args.work)
