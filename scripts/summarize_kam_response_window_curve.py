#!/usr/bin/env python3
"""Summarize the four-way native speed/quality curve and disjoint book check."""
import argparse
from pathlib import Path

import numpy as np

from kam_adapter_preservation import SEEDS, digest
from kam_math_kl_protocol import write_json
from kam_native_attention_protocols import (
    TAIL_LAYOUTS, TAIL_POLICY, WIDE_TAIL_POLICY, WIDE_TAIL_PROTOCOL, WIDE_TAIL_READERS, WINDOW_PG19_PROTOCOL,
)
from kam_paired_evidence_metrics import continuous_interval
from prepare_kam_evidence_loss import read
from prepare_kam_musique_answerability import CLASSES
from summarize_kam_answer_abstention_fit import GROUNDED, receipts
from summarize_kam_response_tail_flash import load_quality, summarize_timing

WIDTHS = ("4096", "8192")
TARGETS = ("1024", "256", "32")


def book_check(work, keys, hashes):
    fixture = work / "transfer-manifest.json"
    book_ids = [r["id"] for r in read(fixture)["pg19"]]
    assert len(set(book_ids)) == 23
    cases = {w: {m: {cut: [] for cut in TARGETS} for m in WIDE_TAIL_READERS} for w in WIDTHS}
    max_reference_delta = {w: {m: 0. for m in ("flash", "protected")} for w in WIDTHS}
    for seed in SEEDS:
        path = work / f"response-window-pg19-{seed}-{GROUNDED}.json"
        reference = work / f"answer-abstention-pg19-{seed}-{GROUNDED}.json"
        hashes[path.stem], hashes[reference.stem] = digest(path), digest(reference)
        data, prior = read(path), read(reference)
        key = keys[seed, GROUNDED]
        assert data["fit_protocol"] == key["protocol"] and data["protocol"] == WINDOW_PG19_PROTOCOL
        assert all(data[k] == v for k, v in key.items() if k != "protocol")
        assert all(prior[k] == v for k, v in key.items())
        assert data["pg19_fixture_sha256"] == prior["pg19_fixture_sha256"] == digest(fixture)
        assert tuple(map(str, data["targets"])) == TARGETS and set(data["widths"]) == set(WIDTHS)
        for width, panel in data["widths"].items():
            assert set(panel) == set(WIDE_TAIL_READERS)
            reference_windows = {len(r["nll"]) for r in prior["results"]["protected"][width]}
            assert len(reference_windows) == 1
            expected_windows = reference_windows.pop()
            assert expected_windows > 0
            for mode, books in panel.items():
                assert [r["id"] for r in books] == book_ids
                assert all(set(r["nll"]) == set(TARGETS) for r in books)
                for cut in TARGETS:
                    matched = np.asarray([r["nll"][cut] for r in books], dtype=float)
                    assert matched.shape == (len(book_ids), expected_windows) and np.isfinite(matched).all()
                    cases[width][mode][cut].append(matched.mean(axis=1))
                    if cut == "1024" and mode in max_reference_delta[width]:
                        expected = prior["results"][mode][width]
                        assert [r["id"] for r in expected] == book_ids
                        error = float(np.max(np.abs(matched - np.asarray([r["nll"] for r in expected]))))
                        max_reference_delta[width][mode] = max(max_reference_delta[width][mode], error)
    assert max(value for record in max_reference_delta.values() for value in record.values()) < .001
    results = {}
    for width in WIDTHS:
        results[width] = {}
        for cut in TARGETS:
            nll = {m: np.stack(cuts[cut]) for m, cuts in cases[width].items()}
            paired = {}
            for mode, values in nll.items():
                delta = continuous_interval(values - nll["protected"], np.asarray(book_ids))
                paired[mode] = delta | {
                    "relative_perplexity_change": float(np.expm1(delta["mean_delta"])),
                    "relative_perplexity_interval": np.expm1(delta["paired_family_bootstrap95_given_seeds"]).tolist(),
                }
            results[width][cut] = {"perplexity": {m: float(np.exp(v.mean())) for m, v in nll.items()},
                                  "vs_protected": paired}
    primary = {m: results["8192"]["1024"]["vs_protected"][m]["relative_perplexity_interval"][1] <= .005
               for m in (TAIL_POLICY, WIDE_TAIL_POLICY)}
    return {"results": results, "retention_gates": primary, "max_nll_window_delta_vs_original": max_reference_delta,
            "heldout_books": len(book_ids)}


def summarize(work):
    fixtures = {k: work / path / "manifest.json" for k, (path, _) in TAIL_LAYOUTS.items()}
    checkpoint, _, hashes = receipts(work, work / "answer-abstention-fit" / "manifest.json")
    book = book_check(work, checkpoint, hashes)
    timing = summarize_timing(work, fixtures, checkpoint, hashes, wide=True)
    manifest = fixtures["padded"]
    cases = read(manifest)["cases"]
    assert len(cases) == 116
    expected = [(r["id"], s) for r in cases for s in CLASSES]
    families = np.asarray([r["family"] for r in cases])
    scores = {}
    for mode in WIDE_TAIL_READERS:
        rows = [load_quality(work, "padded", mode, checkpoint[seed, GROUNDED], expected, digest(manifest), hashes)
                for seed in SEEDS]
        scores[mode] = {key: np.stack([r[key] for r in rows]) for key in rows[0]}
    cohorts = {"all": np.ones(len(cases), dtype=bool), "two_hop": np.asarray([q["depth"] == 2 for q in cases]),
               "three_hop": np.asarray([q["depth"] == 3 for q in cases]),
               "terminal_retained": np.asarray([not q["terminal_missing"] for q in cases])}
    quality = {}
    for label, mask in cohorts.items():
        values = {mode: {key: v[:, mask] for key, v in panel.items()} for mode, panel in scores.items()}
        quality[label] = {"questions": int(mask.sum()),
            "metrics": {m: {k: {"mean": float(v.mean()), "by_seed": v.mean(axis=1).tolist()} for k, v in d.items()}
                        for m, d in values.items()},
            "wide_minus": {m: {k: continuous_interval(values[WIDE_TAIL_POLICY][k] - v, families[mask]) for k, v in d.items()}
                           for m, d in values.items() if m != WIDE_TAIL_POLICY}}
    outcome = quality["all"]["wide_minus"][TAIL_POLICY]
    intact = outcome["answer_em_present"]
    quality_ok = (intact["mean_delta"] >= .05 and intact["paired_family_bootstrap95_given_seeds"][0] > 0
                  and sum(v > 0 for v in intact["by_seed"]) >= 2
                  and outcome["pair_correct"]["paired_family_bootstrap95_given_seeds"][0] > -.03)
    timing_ok = timing["padded"]["paired_tail_seconds_ratio_p50_p95"][TAIL_POLICY][0] <= 1.05
    return {"protocol": WIDE_TAIL_PROTOCOL, "quality_gate": quality_ok, "timing_gate": timing_ok,
            "wide_primary_gate": quality_ok and timing_ok, "quality": quality, "timing": timing,
            "language": book, "raw_sha256": hashes}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("work", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    write_json(args.output, summarize(args.work))
