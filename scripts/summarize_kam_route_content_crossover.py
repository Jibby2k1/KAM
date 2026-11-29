#!/usr/bin/env python3
"""Estimate within-position content preference on the held-out crossover."""
import argparse
from pathlib import Path

import numpy as np

from kam_adapter_preservation import SEEDS, digest
from kam_math_kl_protocol import write_json
from kam_route_supervision_protocol import LAYERS, OBJECTIVES
from prepare_kam_evidence_loss import read
from prepare_kam_route_content_crossover import PLACEMENTS, PROTOCOL
from summarize_kam_distant_ablation import continuous_interval, margin_panel
from summarize_kam_pretrained_endpoint_selection import family_difference


def summarize(work):
    fixture = work / "mu-route-content-crossover" / "manifest.json"
    spec = read(fixture)
    assert spec["protocol"] == PROTOCOL
    rows = spec["questions"]
    expected = [(r["id"], r["family"], order) for r in rows for order in (0, 1)]
    family, linked = (np.asarray([r[k] for r in rows]) for k in ("family", "linked"))
    assert len(rows) == 64 and linked.sum() == 32
    suffixes = ("site_a", "site_b", "both")
    raw, hashes = {}, {}
    for style, objective in (("fixed", OBJECTIVES[1]), ("varied", OBJECTIVES[0]), ("varied", OBJECTIVES[1])):
        hits, accuracy = {}, {}
        for placement in PLACEMENTS:
            hits[placement], accuracy[placement] = [], []
        for seed in SEEDS:
            name = f"{seed}-{objective}"
            source = work / f"route-content-{style}-{name}.json"
            prior = work / f"{'direct' if style == 'fixed' else 'position'}-train-{name}.json"
            item, anchor = map(read, (source, prior))
            assert (item["protocol"], item["fit_type"], item["seed"], item["objective"]) == (PROTOCOL, style, seed, objective)
            assert item["fixture_sha256"] == digest(fixture) and item["adapter_sha256"] == anchor["adapter_sha256"]
            hashes[source.stem] = digest(source)
            for placement in PLACEMENTS:
                record = item["outcomes"][placement]
                assert [r["id"] for r in record["coverage"]] == [r["id"] for r in rows]
                layer = [[r["layer_hits"][str(l)] for l in LAYERS] for r in record["coverage"]]
                assert all(v["heads"] == 64 and 0 <= v["both"] <= min(v["site_a"],v["site_b"]) <= 64
                           and v["site_a"]+v["site_b"]-v["both"] <= 64 for group in layer for v in group)
                hits[placement].append([[[v[s]/v["heads"] for s in suffixes] for v in group] for group in layer])
                accuracy[placement].append(margin_panel(record["retrieval"], expected, exact=True) > 0)
        a, b = (np.stack(hits[p]) for p in PLACEMENTS)
        first, second = (np.stack(accuracy[p]) for p in PLACEMENTS)
        delta_a, delta_b = a[..., 0] - b[..., 0], b[..., 1] - a[..., 1]
        contrast = (delta_a + delta_b) / 2
        table = {}
        for cohort, keep in {"all": np.ones_like(linked), "linked": linked, "unlinked": ~linked}.items():
            groups = family[keep]
            table[cohort] = {"content_preference": continuous_interval(contrast.mean(-1)[:, keep], groups),
                "site_a_preference": continuous_interval(delta_a.mean(-1)[:, keep], groups),
                "site_b_preference": continuous_interval(delta_b.mean(-1)[:, keep], groups),
                "content_preference_by_layer": dict(zip(LAYERS, contrast[:, keep].mean(axis=(0,1)).tolist(), strict=True)),
                "both_hit_fraction": {p: float(v[:, keep, :, 2].mean()) for p,v in zip(PLACEMENTS, (a,b), strict=True)},
                "accuracy": {p: float(v[:, keep].mean()) for p,v in zip(PLACEMENTS, (first,second), strict=True)},
                "gold_second_minus_first_accuracy": family_difference(second[:, keep], first[:, keep], groups)}
        raw[f"{style}-{objective}"] = table
    primary = raw[f"varied-{OBJECTIVES[1]}"]["all"]["content_preference"]
    decision = primary["mean_delta"] >= .1 and primary["paired_family_bootstrap95_given_seeds"][0] > 0 and all(
        x > 0 for x in primary["by_seed"])
    return {"protocol": PROTOCOL, "fixture_sha256": digest(fixture), "raw_sha256": hashes,
            "primary_pass": decision, "results": raw}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("work", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    write_json(args.output, summarize(args.work))
