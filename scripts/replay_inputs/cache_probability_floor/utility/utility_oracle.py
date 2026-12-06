"""Commission utility learning on previously opened panels only."""
import argparse
from pathlib import Path

import numpy as np

from guard import prepare, repair
from held import snapshot
from native_tape import sha, write
from score import means
from signed import SEEDS, read
from verifier import load

FLOOR = .15
OPENED = ("wiki-0", "wiki-1", "crec-0", "crec-1")


def rank_oracle(data, w):
    eligible = data["far"] & data["gold"]
    hit = eligible.any(1)
    dose = (w * data["far"]).sum(1)
    far_oracle = np.zeros_like(w)
    far_oracle[np.arange(len(w)), eligible.argmax(1)] = dose
    oracle = np.where(hit[:, None] & data["far"], far_oracle, w)
    # Equal cap on the magnitude of each record-logit change, with the same dose.
    factor = np.where(eligible, 2., .5)
    weighted = w * data["far"] * factor
    bounded = weighted * (dose / np.maximum(weighted.sum(1), 1e-300))[:, None]
    bounded = np.where(hit[:, None] & data["far"], bounded, w)
    for candidate in (oracle, bounded):
        np.testing.assert_allclose(candidate.sum(1), w.sum(1), rtol=0, atol=2e-14)
        np.testing.assert_array_equal(candidate[~data["far"]], w[~data["far"]])
        np.testing.assert_array_equal(candidate[~hit], w[~hit])
    return hit & (dose > 0), dose, oracle, bounded


def aggregate_panel(data, controller_list):
    ids, doc_i = np.unique(data["docs"], return_inverse=True)
    bootstrap = np.random.default_rng(693991).integers(len(ids), size=(20000, len(ids)))
    accumulator = {k: [] for k in (
        "count", "hit_count", "dose", "target_dose", "raw_full", "guarded_full",
        "raw_bounded", "guarded_bounded", "base_nll", "raw_nll", "guarded_nll")}
    for old, free in controller_list:
        w, g, q = prepare(data, old, free)
        hit, dose, full, bounded = rank_oracle(data, w)
        start, best, partial = [repair(data, vote, g, q, FLOOR) for vote in (w, full, bounded)]
        result = {
            "count": np.ones(len(w)),
            "hit_count": hit,
            "dose": q * g * dose,
            "target_dose": q * g * (w * data["gold"] * data["far"]).sum(1),
            "base_nll": -np.log(data["p"]),
            "raw_nll": -np.log(start["raw"]),
            "guarded_nll": -np.log(start["repair"]),
        }
        for field, metric in (("raw", "raw"), ("repair", "guarded")):
            baseline = np.log(start[field])
            for label, trial in (("full", best), ("bounded", partial)):
                diff = np.log(trial[field]) - baseline
                if label == "full" or field == "raw":
                    assert (diff >= -1e-10).all(), (field, label, diff.min())
                np.testing.assert_array_equal(diff[~hit], 0.)
                result[f"{metric}_{label}"] = diff
        for k, val in result.items():
            accumulator[k].append(np.bincount(doc_i, weights=val, minlength=len(ids)))
    n = np.array(accumulator.pop("count"))
    h = np.array(accumulator["hit_count"])
    totals = {k: means(np.array(v), n, bootstrap) for k, v in accumulator.items()}
    return dict(documents=len(ids), targets=int(n[0].sum()), metrics=totals,
                on_hit={k: means(np.array(accumulator[k]), h, bootstrap)
                        for k in ("raw_full", "guarded_full", "raw_bounded", "guarded_bounded")})


def audit(record, prior, output):
    pinned = read(record / "run" / "SEAL.json")
    features = record / "features"
    assert pinned["features"]["opened"] == sha(features / "opened-features.json")
    prior_seal = prior / "run" / "SEAL.json"
    assert pinned["prior"] == sha(prior_seal)
    signed_models = read(prior_seal)
    controller_list = [[snapshot(prior, signed_models, seed, arm)
                        for arm in ("preserve", "free")] for seed in SEEDS]
    panels = {k: aggregate_panel(load(features, "opened", k), controller_list) for k in OPENED}
    gate = {k: v["metrics"]["guarded_bounded"]["mean"] >= .002
            and v["metrics"]["guarded_bounded"]["ci"][0] > 0
            for k, v in panels.items() if k.endswith("-0")}
    write(output, dict(panels=panels, advance=all(gate.values()), gate=gate,
                       opened_manifest=pinned["features"]["opened"], seeds=SEEDS))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("record", "prior", "output"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    audit(args.record, args.prior, args.output)
