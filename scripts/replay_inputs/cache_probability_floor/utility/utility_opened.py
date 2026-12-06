"""Audit fitted readout geometry on the four already-opened conditions."""
import argparse
from pathlib import Path

import numpy as np

from evaluate import cut
from guard import prepare, repair, verify_vote
from held import snapshot
from native_tape import sha, write
from score import means
from signed import SEEDS, read
from utility_fit import design, objective
from utility_oracle import OPENED
from verifier import MODES, load


def summarize(doc, n_doc, bootstrap, observations):
    shapes = np.bincount(doc, minlength=n_doc)
    count = np.broadcast_to(shapes, (len(SEEDS), n_doc))
    return {key: means(np.array([np.bincount(doc, weights=values, minlength=n_doc)
                                 for values in per_seed]), count, bootstrap)
            for key, per_seed in observations.items()}


def panel(d, arms):
    docs, doc = np.unique(d["docs"], return_inverse=True)
    boot = np.random.default_rng(938518).integers(len(docs), size=(20_000, len(docs)))
    scores = {}
    geometry = {}
    for seed, (controller, authentic, utility) in zip(SEEDS, arms, strict=True):
        w, g, q = prepare(d, *controller)
        baseline = repair(d, w, g, q, .15)
        for mode, width in zip(MODES, (4, 6), strict=True):
            dx = design(d, w, g, q, width, np.ones(len(w), bool))
            _, grad = objective(np.zeros(width), *dx)
            # Measure direction in the actual centered-score geometry, making
            # the inner product insensitive to row-wise additive shifts.
            chosen = d["far"] & d["valid"]
            features = d["verify"][:, :, :width].astype(float)
            sizes = np.maximum(chosen.sum(1), 1)
            mean = (features * chosen[:, :, None]).sum(1) / sizes[:, None]
            centered = (features - mean[:, None, :])[chosen]
            metric = centered.T @ centered / len(centered)
            truth = d["gold"] & chosen
            rulers = {}
            for objective_name, arm in (("authentic", authentic), ("utility", utility)):
                label = f"{objective_name}_{mode}"
                co = np.asarray(arm[mode]["coefficients"])
                candidate = verify_vote(d, w, co, arm[mode]["selected"])
                p = repair(d, candidate, g, q, .15)
                eligible, damage = cut(d, candidate, g, q)
                wr = scores.setdefault(label, {k: [] for k in ("raw", "protected", "value_dose", "value_cost")})
                wr["raw"].append(np.log(p["raw"]) - np.log(baseline["raw"]))
                wr["protected"].append(np.log(p["repair"]) - np.log(baseline["repair"]))
                wr["value_dose"].append(eligible)
                wr["value_cost"].append(np.where(eligible, damage, 0.))
                rulers[label] = dict(
                    rms=float(np.sqrt(co @ metric @ co)),
                    native_loss_direction=float(grad @ co),
                    strength=arm[mode]["selected"],
                    centered_target_score=float((centered @ co)[truth[chosen]].mean()))
            au, ut = [np.asarray(a[mode]["coefficients"]) for a in (authentic, utility)]
            denominator = np.sqrt((au @ metric @ au) * (ut @ metric @ ut))
            rulers["feature_cosine"] = float(au @ metric @ ut / denominator) if denominator else None
            geometry[f"{seed}/{mode}"] = rulers
    return dict(targets=len(doc), documents=len(docs), geometry=geometry,
                methods={k: summarize(doc, len(docs), boot, v) for k, v in scores.items()})


def audit(record, prior, directory):
    pinned = read(record / "run" / "SEAL.json")
    features = record / "features"
    previous = prior / "run" / "SEAL.json"
    assert pinned["prior"] == sha(previous)
    assert pinned["features"]["opened"] == sha(features / "opened-features.json")
    oracle = directory / "oracle.json"
    assert read(oracle)["advance"]
    controllers = []
    cutoffs = {}
    for seed in SEEDS:
        pa = record / "run" / f"fit-{seed}.json"
        pu = directory / f"utility-{seed}.json"
        assert pinned["fits"][pa.name] == sha(pa)
        u = read(pu)
        assert u["seed"] == seed and u["oracle"] == sha(oracle)
        assert u["prior"] == sha(previous) and u["features"] == pinned["features"]["dev"]
        c = [snapshot(prior, read(previous), seed, m) for m in ("preserve", "free")]
        controllers.append((c, read(pa)["controllers"], u["controllers"]))
        cutoffs[pu.name] = sha(pu)
    rows = {k: panel(load(features, "opened", k), controllers) for k in OPENED}
    write(directory / "utility-opened.json", dict(panels=rows, fit_commitments=cutoffs,
          manifest=pinned["features"]["opened"], oracle=sha(oracle)))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for path in ("record", "prior", "output"):
        p.add_argument(path, type=Path)
    a = p.parse_args()
    audit(a.record, a.prior, a.output)
