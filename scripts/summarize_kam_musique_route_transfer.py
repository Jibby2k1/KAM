#!/usr/bin/env python3
"""Audit cross-corpus position transfer with paired question-family estimates."""
import argparse
from pathlib import Path

import numpy as np

from kam_adapter_preservation import SEEDS, digest
from kam_math_kl_protocol import write_json
from kam_route_supervision_protocol import LAYERS, OBJECTIVES
from prepare_kam_evidence_loss import read
from prepare_kam_musique_route_transfer import OFFSET, PER_LINK, PROTOCOL, WIDTH
from summarize_kam_distant_ablation import continuous_interval, margin_panel
from summarize_kam_pretrained_endpoint_selection import family_difference


def summarize(work):
    manifest = work / "musique-route-transfer" / "manifest.json"
    locked = read(manifest)
    assert (locked["protocol"], locked["offsets"], locked["width"]) == (PROTOCOL, OFFSET, WIDTH)
    rows = locked["questions"]
    ids = [r["id"] for r in rows]
    family, linked = (np.asarray([r[k] for r in rows]) for k in ("family", "linked"))
    assert len(set(ids)) == len(ids) == 2*PER_LINK and linked.sum() == PER_LINK
    expected = [(r["id"], r["family"], i) for r in rows for i in (0, 1)]
    specs = (("fixed", OBJECTIVES[1]), *(("varied", objective) for objective in OBJECTIVES))
    outcomes, hashes = {}, {}
    for design, objective in specs:
        receipt = "direct-train" if design == "fixed" else "position-train"
        for seed in SEEDS:
            path = work / f"musique-route-transfer-{design}-{seed}-{objective}.json"
            train = work / f"{receipt}-{seed}-{objective}.json"
            source, fit = map(read, (path, train))
            assert (source["protocol"], source["training_placement"], source["seed"], source["objective"]) == (
                PROTOCOL, design, seed, objective)
            assert (source["fixture_sha256"], source["fit_receipt_sha256"]) == (digest(manifest), digest(train))
            assert source["adapter_sha256"] == fit["adapter_sha256"]
            modes = {"protected"} if design == "fixed" else {"protected", "flash"}
            assert set(source["outcomes"]) == modes
            for runtime, cells in source["outcomes"].items():
                assert set(cells) == set(OFFSET)
                for location, cell in cells.items():
                    margin = margin_panel(cell["retrieval"], expected, exact=True)
                    fractions = None
                    if runtime == "protected":
                        assert [row["id"] for row in cell["route_hits"]] == ids
                        fractions = np.asarray([[r["fraction"][str(k)] for k in LAYERS] for r in cell["route_hits"]])
                        assert fractions.shape == (len(ids), len(LAYERS)) and ((0 <= fractions) & (fractions <= 1)).all()
                    else:
                        assert not cell["route_hits"]
                    outcomes[seed, design, objective, runtime, location] = margin > 0, fractions
            hashes[path.stem] = digest(path)

    table = {}
    for runtime in ("protected", "flash"):
        designs = specs if runtime == "protected" else specs[1:]
        by_location = {}
        for location in OFFSET:
            panels = {key: np.stack([outcomes[seed, *key, runtime, location][0] for seed in SEEDS]) for key in designs}
            by_group = {}
            for group, keep in {"all": np.ones_like(linked), "linked": linked, "unlinked": ~linked}.items():
                var = panels["varied", OBJECTIVES[1]][:, keep]
                baseline = panels["varied", OBJECTIVES[0]][:, keep]
                results = {"mirror_accuracy": {"_".join(k): float(v[:, keep].mean()) for k, v in panels.items()},
                           "varied_route_minus_endpoint_accuracy": family_difference(var, baseline, family[keep])}
                if runtime == "protected":
                    hits = {key: np.stack([outcomes[seed, *key, runtime, location][1][keep]
                                           for seed in SEEDS]) for key in designs}
                    fixed, varied = (hits[mode, OBJECTIVES[1]] for mode in ("fixed", "varied"))
                    results |= {"hits_by_layer": {"_".join(k): dict(zip(LAYERS,v.mean(axis=(0, 1)).tolist(), strict=True))
                                                  for k, v in hits.items()},
                                "hits_fraction": {"_".join(k): float(v.mean()) for k, v in hits.items()},
                                "varied_minus_fixed_route_hits": continuous_interval((varied-fixed).mean(-1), family[keep])}
                by_group[group] = results
            by_location[location] = by_group
        table[runtime] = by_location
    decisions = {}
    for location in ("shifted", "far"):
        p = table["protected"][location]["all"]
        hit, acc = (p[k] for k in ("varied_minus_fixed_route_hits", "varied_route_minus_endpoint_accuracy"))
        decisions[location] = {"route_recovery": hit["mean_delta"] >= .15 and
            hit["paired_family_bootstrap95_given_seeds"][0] > 0 and sum(x > 0 for x in hit["by_seed"]) >= 2,
            "endpoint_noninferiority": acc["paired_family_bootstrap95_given_seeds"][0] > -.05}
    return {"protocol": PROTOCOL, "fixture_sha256": digest(manifest), "questions": len(rows),
            "families": len(set(family)), "raw_sha256": hashes, "decisions": decisions, "outcomes": table}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("work", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    write_json(args.output, summarize(args.work))
