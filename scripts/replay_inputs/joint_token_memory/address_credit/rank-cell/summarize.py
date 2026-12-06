"""Estimate paired host/seed changes in shortlist margins and fragility."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from scale.summarize import AGES, SEEDS, interval, read

ARMS = ("dot", "positive", "sham")
BANDS = ("near", "far")


def describe(array):
    radius, margin, separation = (array[..., i] for i in (1, 2, 3))
    finite = radius >= 0
    audit = array[..., 9] > 0
    recovered = (array[..., 7] > 0) & audit
    eligible = array[..., 6] > 0
    support = array[..., 7] > 0

    def quantiles(x):
        return np.quantile(x, [.1, .5, .9]).tolist() if x.size else None

    def mean_or_none(x):
        return float(x.mean()) if x.size else None

    return dict(
        n=int(finite.size), finite=int(finite.sum()), radius_quantiles=quantiles(radius[finite]),
        strict_radius_quantiles=quantiles(radius[finite & (array[..., 4] == 0)]),
        raw_margin_quantiles=quantiles(margin), separation_quantiles=quantiles(separation[finite]),
        duplicate_share=float(array[..., 4].mean()), distinct_tie_share=float(array[..., 5].mean()),
        near_zero_share=float((finite & (radius <= 1e-7)).mean()),
        float32_parity=float(array[..., 8].mean()), perturbation_audit=int(audit.sum()),
        inside_preservation=mean_or_none(array[..., 10][audit]),
        targeted_preservation=mean_or_none(array[..., 11][audit]),
        random_preservation=mean_or_none(array[..., 12][audit]),
        targeted_hit_preservation=mean_or_none(array[..., 13][recovered]),
        random_hit_preservation=mean_or_none(array[..., 14][recovered]),
        eligible=int(eligible.sum()), eligible_recovery=mean_or_none(support[eligible]),
    )


def summarize(study, scale):
    seal = hashlib.sha256((scale / "SEALED.json").read_bytes()).hexdigest()
    protocol = hashlib.sha256((study / "PROTOCOL.md").read_bytes()).hexdigest()
    rows = {}
    ids = None
    for arm in ARMS:
        rows[arm] = []
        for seed in SEEDS:
            trial = read(study / "results" / f"{seed}-{arm}.json")
            assert (trial["seed"], trial["arm"], trial["seal"], trial["protocol"]) == (
                seed, arm, seal, protocol)
            if ids is None:
                ids = trial["rows"]
            assert trial["rows"] == ids and len(set(ids)) == 32
            assert set(trial["ages"]) == set(map(str, AGES))
            rows[arm].append(trial["ages"])

    rng = np.random.default_rng(293102)
    host_draw = rng.multinomial(32, np.full(32, 1 / 32), size=12000)
    seed_draw = rng.multinomial(3, np.full(3, 1 / 3), size=len(host_draw))
    panels = {}
    for band in BANDS:
        ages = {}
        for age in AGES:
            raw = {arm: np.asarray([x[str(age)][band] for x in trials], dtype=np.float64)
                   for arm, trials in rows.items()}
            assert all(x.shape == (3, 32, 16, 15) for x in raw.values())
            if age == 0:
                for arm in ("dot", "sham"):
                    np.testing.assert_array_equal(raw["positive"], raw[arm])
            ref = raw["positive"]
            out = {}
            for arm in ("dot", "sham"):
                other = raw[arm]
                np.testing.assert_array_equal(ref[..., 6], other[..., 6])
                eligible = ref[..., 6]
                recovery = ((ref[..., 7] - other[..., 7]) * eligible).sum(-1)
                paired = (ref[..., 1] >= 0) & (other[..., 1] >= 0)
                radial = np.where(paired, ref[..., 1] - other[..., 1], 0.)
                out[arm] = dict(
                    recovery=interval(recovery, eligible.sum(-1), host_draw, seed_draw),
                    radius=interval(radial.sum(-1), paired.sum(-1), host_draw, seed_draw),
                )
            ages[age] = dict(metrics={arm: describe(x) for arm, x in raw.items()}, contrasts=out)
        panels[band] = ages
    return dict(seal=seal, protocol=protocol, panels=panels)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("study", type=Path)
    parser.add_argument("scale", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    args.out.write_text(json.dumps(summarize(args.study, args.scale), indent=2, allow_nan=False) + "\n")
