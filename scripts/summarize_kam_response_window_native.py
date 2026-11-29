#!/usr/bin/env python3
"""Verify the separate fixed 256-query native full-list confirmation."""
import argparse
from pathlib import Path

import numpy as np

from kam_adapter_preservation import SEEDS, digest
from kam_math_kl_protocol import write_json
from kam_native_attention_protocols import TAIL_POLICY, WIDE_TAIL_POLICY, WIDE_TAIL_PROTOCOL, WIDE_TAIL_READERS
from kam_paired_evidence_metrics import continuous_interval
from prepare_kam_evidence_loss import read
from prepare_kam_musique_answerability import CLASSES
from summarize_kam_answer_abstention_fit import GROUNDED, receipts
from summarize_kam_response_tail_flash import load_quality


def summarize(work):
    fit = work / "answer-abstention-fit" / "manifest.json"
    keys, _, hashes = receipts(work, fit)
    manifest = work / "native-generation" / "manifest.json"
    cases = read(manifest)["cases"]
    assert len(cases) == 116
    expected = [(r["id"], s) for r in cases for s in CLASSES]
    families = np.asarray([r["family"] for r in cases])
    scores = {}
    for mode in WIDE_TAIL_READERS:
        rows = [load_quality(work, "full", mode, keys[s, GROUNDED], expected, digest(manifest), hashes) for s in SEEDS]
        scores[mode] = {key: np.stack([r[key] for r in rows]) for key in rows[0]}
    masks = {"all": np.ones(len(cases), dtype=bool), "two_hop": np.asarray([r["depth"] == 2 for r in cases]),
             "three_hop": np.asarray([r["depth"] == 3 for r in cases]),
             "terminal_retained": np.asarray([not r["terminal_missing"] for r in cases])}
    panels = {}
    for name, mask in masks.items():
        values = {mode: {k: v[:, mask] for k, v in result.items()} for mode, result in scores.items()}
        panels[name] = {"questions": int(mask.sum()),
            "metrics": {m: {k: {"mean": float(v.mean()), "by_seed": v.mean(axis=1).tolist()} for k, v in r.items()}
                        for m, r in values.items()},
            "wide_minus": {m: {k: continuous_interval(values[WIDE_TAIL_POLICY][k] - v, families[mask]) for k, v in r.items()}
                           for m, r in values.items() if m != WIDE_TAIL_POLICY}}
    comparison = panels["all"]["wide_minus"][TAIL_POLICY]
    intact = comparison["answer_em_present"]
    quality = (intact["mean_delta"] >= .05 and intact["paired_family_bootstrap95_given_seeds"][0] > 0
               and sum(v > 0 for v in intact["by_seed"]) >= 2
               and comparison["pair_correct"]["paired_family_bootstrap95_given_seeds"][0] > -.03)
    return {"protocol": WIDE_TAIL_PROTOCOL, "layout": "full", "quality_gate": quality,
            "fixture_sha256": digest(manifest), "results": panels, "raw_sha256": hashes}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("work", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    write_json(args.output, summarize(args.work))
