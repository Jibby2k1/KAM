"""Seal the frozen utility transfer, then compute paired held metrics."""
import argparse
from pathlib import Path

import numpy as np

from guard import prepare, repair, verify_vote
from held import snapshot
from native_tape import sha, write
from score import means
from signed import SEEDS, read
from utility_opened import panel
from verifier import load

COHORTS = ("book", "fr")
OFFSETS = (0, 1, 3)
CAP = .15
PRACTICAL = .001


def commitments(record, prior, utility, root):
    previous = prior / "run" / "SEAL.json"
    signed = read(record / "run" / "SEAL.json")
    assert signed["prior"] == sha(previous)
    native_check = read(root / "features" / "transfer-features.json")
    assert native_check["source"] == sha(root / "tape" / "receipt.json")
    assert set(native_check["roles"]) == {f"{c}-{o}" for c in COHORTS for o in OFFSETS}
    assert read(root / "tape" / "receipt.json")["sources"] == sha(root / "clean-receipt.json")
    oracle = sha(utility / "oracle.json")
    files = {}
    controllers = []
    for seed in SEEDS:
        authentic = record / "run" / f"fit-{seed}.json"
        fit = utility / f"utility-{seed}.json"
        assert signed["fits"][authentic.name] == sha(authentic)
        p = read(fit)
        assert (p["seed"], p["oracle"], p["prior"], p["features"]) == (
            seed, oracle, signed["prior"], signed["features"]["dev"])
        files[fit.name] = sha(fit)
        old = [snapshot(prior, read(previous), seed, key) for key in ("preserve", "free")]
        controllers.append((old, read(authentic)["controllers"], p["controllers"]))
    frozen = dict(features=sha(root / "features" / "transfer-features.json"), fits=files,
                  provenance=sha(previous), protocol=sha(root / "TRANSFER_PROTOCOL.md"),
                  source_prep=sha(root / "clean-receipt.json"),
                  original_run=sha(record / "run" / "SEAL.json"), code=sha(Path(__file__)),
                  oracle=oracle)
    return frozen, controllers


def extend(data, controllers, report):
    docs, classes = np.unique(data["docs"], return_inverse=True)
    boot = np.random.default_rng(938518).integers(len(docs), size=(20000, len(docs)))
    count = np.repeat(np.bincount(classes)[None, :], len(SEEDS), axis=0)
    all_raw = {"count": []}
    all_protected = {}
    paired = []
    outcomes = []
    extremes = {}
    for (old, free), authentic, utility in controllers:
        w, g, q = prepare(data, old, free)
        baseline = repair(data, w, g, q, CAP)
        arms = {"unverified": baseline}
        for mode in ("source", "query"):
            for name, coefficients in (("utility", utility), ("authentic", authentic)):
                row = coefficients[mode]
                candidate = verify_vote(data, w, np.asarray(row["coefficients"]), row["selected"])
                arms[f"{name}_{mode}"] = repair(data, candidate, g, q, CAP)
        all_raw["count"].append(-np.log(data["p"]))
        qualifiers = data["source_ok"] & data["far"] & data["valid"]
        n = qualifiers.sum(1)
        source_data = data["verify"][:, :, :6]
        seed_geometry = {}
        for name, probabilities in arms.items():
            all_raw.setdefault(name, []).append(-np.log(probabilities["raw"]))
            all_protected.setdefault(name, []).append(-np.log(probabilities["repair"]))
            extremes[name] = max(extremes.get(name, 0.), float((-np.log(probabilities["minimum"])).max()))
            if not name.endswith("_source"):
                continue
            row = (utility if name.startswith("utility") else authentic)["source"]
            z = source_data @ np.asarray(row["coefficients"])
            mean = (z * qualifiers).sum(1) / np.maximum(n, 1)
            gold = qualifiers & data["gold"]
            rival = qualifiers & ~data["gold"]
            usable = gold.any(1) & rival.any(1)
            z = z - mean[:, None]
            contrast = ((z * gold).sum(1) / np.maximum(gold.sum(1), 1)
                        - (z * rival).sum(1) / np.maximum(rival.sum(1), 1))
            seed_geometry[name] = (int(usable.sum()), float(contrast[usable].mean()))
        a = all_protected["utility_query"][-1] - all_protected["utility_source"][-1]
        paired.append(np.bincount(classes, weights=a))
        outcomes.append(seed_geometry)
    assert max(extremes.values()) <= CAP + 1e-9
    aggregate = lambda v: means(np.array([np.bincount(classes, weights=x) for x in v]), count, boot)
    report["nll"] = dict(raw={k: aggregate(v) for k, v in all_raw.items()},
                         protected={k: aggregate(v) for k, v in all_protected.items()})
    report["byte_perplexity"] = {kind: {k: float(np.exp(v["mean"])) for k, v in values.items()}
                                 for kind, values in report["nll"].items()}
    report["utility_source_over_query"] = means(np.array(paired), count, boot)
    report["worst_added_nll"] = extremes
    report["source_observed_target_minus_rival_score"] = outcomes
    return report


def score(root, frozen, controllers, output):
    assert read(root / "TRANSFER_SEAL.json") == frozen
    panels = {}
    for cohort in COHORTS:
        native = load(root / "features", "transfer", f"{cohort}-0")
        for offset in OFFSETS:
            key = f"{cohort}-{offset}"
            data = native if offset == 0 else load(root / "features", "transfer", key)
            for field in ("p", "docs", "far", "valid"):
                np.testing.assert_array_equal(data[field], native[field])
            np.testing.assert_array_equal(data["values"][~data["far"]], native["values"][~data["far"]])
            panels[key] = extend(data, controllers, panel(data, controllers))
    gate = lambda m: m["mean"] >= PRACTICAL and m["ci"][0] > 0
    decisions = {}
    for cohort in COHORTS:
        native = panels[f"{cohort}-0"]
        stress = panels[f"{cohort}-3"]["methods"]["utility_source"]["protected"]
        decisions[cohort] = dict(native=gate(native["methods"]["utility_source"]["protected"]),
                                 above_query=gate(native["utility_source_over_query"]),
                                 shifted_loss_resolved=stress["ci"][1] < 0)
    write(output, dict(panels=panels, decisions=decisions, seal=sha(root / "TRANSFER_SEAL.json")))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("phase", choices=("seal", "score"))
    for path in ("record", "prior", "utility", "transfer"):
        p.add_argument(path, type=Path)
    args = p.parse_args()
    freeze, arms = commitments(args.record, args.prior, args.utility, args.transfer)
    if args.phase == "seal":
        path = args.transfer / "TRANSFER_SEAL.json"
        assert not path.exists()
        write(path, freeze)
    else:
        score(args.transfer, freeze, arms, args.transfer / "transfer-result.json")
