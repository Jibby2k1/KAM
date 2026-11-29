#!/usr/bin/env python3
"""Replay fixed-position and learned route coverage before and after bridge relocation."""
import argparse
from pathlib import Path

import numpy as np

from kam_adapter_preservation import SEEDS, digest
from kam_math_kl_protocol import write_json
from kam_route_supervision_protocol import LAYERS, OBJECTIVES
from prepare_kam_direct_route_position import PLACEMENTS, PROTOCOL, WIDTHS
from prepare_kam_evidence_loss import read
from summarize_kam_distant_ablation import continuous_interval, margin_panel
from summarize_kam_pretrained_endpoint_selection import family_difference

CELLS = {"endpoint": (OBJECTIVES[0], "protected"), "static-pin": (OBJECTIVES[0], "static-pin"),
         "route-trained": (OBJECTIVES[1], "protected")}


def summarize(work):
    position = work / "direct-route-position" / "manifest.json"
    spec = read(position)
    assert spec["protocol"] == PROTOCOL and spec["shift_tokens"] == 512
    original = work / "direct-route-holdout" / "twowiki-manifest.json"
    assert spec["source_sha256"] == digest(original)
    train = work / "bridge-block-audit.json"
    assert spec["training_annotation_sha256"] == digest(train)
    raw, hashes = {}, {}
    for s in SEEDS:
        for objective in OBJECTIVES:
            k = f"{s}-{objective}"
            ev = work / f"direct-position-eval-{k}.json"
            row, base = read(ev), read(work / f"direct-eval-{k}.json")
            assert (row["protocol"], row["seed"], row["objective"], row["adapter_sha256"]) == (
                PROTOCOL, s, objective, base["adapter_sha256"])
            assert row["fixture_sha256"] == digest(position) and row["gpu"] == base["gpu"]
            raw[s, objective] = row["outcomes"]
            hashes[ev.stem] = digest(ev)
    outcomes = {}
    pin_index = spec["static_block_pin"]
    for width in map(str, WIDTHS):
        questions = spec["fixture"][width]["questions"]
        ids = [r["id"] for r in questions]
        families = np.array([r["family"] for r in questions])
        linked = np.array([r["anchored_foil"] for r in questions])
        expected = [(r["id"],r["family"],o) for r in questions for o in (0,1)]
        h, m = {}, {}
        for label, (objective, runtime) in CELLS.items():
            for placement in PLACEMENTS:
                rows = [raw[s,objective][width][runtime][placement] for s in SEEDS]
                assert all([r["id"] for r in v["hits"]] == ids for v in rows)
                h[label,placement] = np.array([[[r["fractions"][str(l)] for l in LAYERS] for r in v["hits"]] for v in rows])
                assert np.isfinite(h[label,placement]).all()
                assert ((h[label,placement] >=0) & (h[label,placement]<=1)).all()
                m[label,placement] = np.stack([margin_panel(r["retrieval"], expected,exact=True) for r in rows])
                if label=="static-pin":
                    optimal=np.array([pin_index in q["bridge_blocks"][placement] for q in questions])
                    assert (h[label,placement][:,optimal,:]==1.).all()
        by_group = {}
        for name,keep in (("all",np.ones_like(linked)),("linked",linked),("unlinked",~linked)):
            choice = {k:cell[:,keep] > 0 for k,cell in m.items()}
            cells = {f"{c}_{p}": {"accuracy": float(choice[c,p].mean()),
                                  "hit_rate": float(h[c,p][:,keep].mean()),
                                  "hit_rate_by_layer": {str(l):float(h[c,p][:,keep,j].mean()) for j,l in enumerate(LAYERS)}}
                     for c in CELLS for p in PLACEMENTS}
            shift = {c: (h[c,"shifted"][:,keep,:] - h[c,"early"][:,keep,:]).mean(-1) for c in CELLS}
            by_group[name] = {"questions": int(keep.sum()), "cells":cells,
                "learned_relative_hit_shift":continuous_interval(shift["route-trained"]-shift["endpoint"], families[keep]),
                "hit_shift": {c:continuous_interval(v,families[keep]) for c,v in shift.items()},
                "accuracy_vs_endpoint": {f"{c}_{p}": family_difference(choice[c,p],choice["endpoint",p],families[keep])
                                        for c in ("static-pin","route-trained") for p in PLACEMENTS},
                "static_label_coverage": {p:float(np.mean([pin_index in q["bridge_blocks"][p]
                                                           for q,use in zip(questions,keep,strict=True) if use]))
                                          for p in PLACEMENTS}}
        outcomes[width] = by_group
    return {"protocol":PROTOCOL,"raw_sha256":hashes,"fixture_sha256":digest(position),
            "static_block_pin":pin_index,"training_pin_hits":spec["train_pin_hits"],
            "training_questions":spec["train_questions"],"shift_tokens":spec["shift_tokens"],"outcomes":outcomes}


if __name__ == "__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("work",type=Path)
    p.add_argument("output",type=Path)
    a=p.parse_args()
    write_json(a.output,summarize(a.work))
