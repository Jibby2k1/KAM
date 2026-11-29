#!/usr/bin/env python3
"""Estimate route contrast when the same candidate becomes relevant."""
import argparse
from pathlib import Path

import numpy as np

from kam_adapter_preservation import SEEDS, digest
from kam_math_kl_protocol import write_json
from kam_route_supervision_protocol import LAYERS, OBJECTIVES
from prepare_kam_evidence_loss import read
from prepare_kam_route_query_specificity import PROTOCOL, VIEWS
from summarize_kam_distant_ablation import continuous_interval, margin_panel


def family_components(rows):
    members = {}
    for row in rows:
        for family in row["families"]:
            members.setdefault(family, set()).update(row["families"])
    group, unseen = {}, set(members)
    while unseen:
        root = min(unseen)
        queue = [root]
        while queue:
            node = queue.pop()
            if node in unseen:
                unseen.remove(node)
                group[node] = root
                queue.extend(members[node] & unseen)
    return np.array([group[row["families"][0]] for row in rows])


def contrasts(samples):
    combined, question_only, endpoints_only = [], [], []
    for orientation in range(2):
        def first_minus_second(q, t):
            x = samples[orientation, q, t]
            # The order-independent reference is body 0's hit minus body 1's hit.
            return (x[..., orientation] - x[..., 1 ^ orientation])
        combined.append((first_minus_second(0, 0)-first_minus_second(1, 1)) / 2)
        question_only.append(sum(first_minus_second(0, t)-first_minus_second(1, t)
                                 for t in range(2)) / 4)
        endpoints_only.append(sum(first_minus_second(q, 0)-first_minus_second(q, 1)
                                  for q in range(2)) / 4)
    return {label: np.mean(values, axis=0) for label, values in
            (("both_cues", combined), ("question", question_only), ("endpoints", endpoints_only))}


def summarize(work):
    fixture = work / "mu-route-query-specificity" / "manifest.json"
    spec = read(fixture)
    assert spec["protocol"] == PROTOCOL
    rows = spec["pairs"]
    families = family_components(rows)
    linked = np.array([r["linked"] for r in rows])
    assert len(rows) >= 24 and linked.sum() >= 12 and (~linked).sum() >= 12
    scopes = {"all": np.ones(len(rows), dtype=bool), "linked": linked, "unlinked": ~linked}
    hashes, raw, panels, accuracy = {}, {}, {}, {}
    for objective in OBJECTIVES:
        hits = {v: [] for v in VIEWS}
        margins = {v: [] for v in VIEWS if v[1] == v[2]}
        for seed in SEEDS:
            name = f"{seed}-{objective}"
            source = work / f"route-query-specificity-{name}.json"
            prior = work / f"position-train-{name}.json"
            record, anchor = map(read, (source, prior))
            assert (record["protocol"], record["seed"], record["objective"]) == (PROTOCOL, seed, objective)
            assert record["fixture_sha256"] == digest(fixture) and record["adapter_sha256"] == anchor["adapter_sha256"]
            hashes[source.stem] = digest(source)
            for v in VIEWS:
                a, q, t = v
                panel = record["outcomes"][f"{a}{q}{t}"]
                assert [r["id"] for r in panel["coverage"]] == [r["id"] for r in rows]
                layers = [[r["layer_hits"][str(l)] for l in LAYERS] for r in panel["coverage"]]
                assert all(int(d["heads"]) == 64 and 0 <= d["both"] <= min(d["site_a"], d["site_b"]) <= 64
                           and d["site_a"]+d["site_b"]-d["both"] <= 64 for group in layers for d in group)
                hits[v].append([[[d[k]/d["heads"] for k in ("site_a","site_b")] for d in group] for group in layers])
                if q == t:
                    expected = [(r["id"], r["families"][q], order) for r in rows for order in (0,1)]
                    margins[v].append(margin_panel(panel["retrieval"], expected, exact=True))
                else:
                    assert panel["retrieval"] == []
        raw[objective] = contrasts({view: np.stack(cells) for view, cells in hits.items()})
        accuracy[objective] = np.stack([np.stack(cells)>0 for cells in margins.values()]).mean(axis=0)

    ctrl, fitted = OBJECTIVES
    for cohort, keep in scopes.items():
        def report(x):
            return continuous_interval(x.mean(axis=-1)[:, keep], families[keep])
        panels[cohort] = {label: {name: report(raw[name][label]) for name in OBJECTIVES} |
                         {"supervision_delta": report(raw[fitted][label]-raw[ctrl][label]),
                          "effect_by_layer": {name: dict(zip(LAYERS, raw[name][label][:, keep].mean(axis=(0,1)).tolist(),
                                                              strict=True)) for name in OBJECTIVES}}
                         for label in raw[fitted]}
        panels[cohort]["congruent_accuracy"] = {name: float(accuracy[name][:, keep].mean()) for name in OBJECTIVES}
        panels[cohort]["congruent_accuracy"]["supervision_delta"] = continuous_interval(
            (accuracy[fitted]-accuracy[ctrl])[:, keep], families[keep])
    target = panels["all"]["both_cues"]["supervision_delta"]
    question = panels["all"]["question"]["supervision_delta"]
    return {"protocol": PROTOCOL, "fixture_sha256": digest(fixture), "raw_sha256": hashes,
            "pairs": len(rows), "cluster_count": len(set(families)),
            "primary_pass": (target["mean_delta"] >= .1 and target["paired_family_bootstrap95_given_seeds"][0] > 0
                             and all(d > 0 for d in target["by_seed"])),
            "isolated_question_effect": question["paired_family_bootstrap95_given_seeds"][0] > 0,
            "outcomes": panels}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("work", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    write_json(args.output, summarize(args.work))
