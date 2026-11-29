#!/usr/bin/env python3
"""Replay the two matched mass edits and their final answer margins."""
import argparse
from itertools import product
from pathlib import Path

import numpy as np

from audit_kam_natural_data import stable
from kam_adapter_preservation import SEEDS, digest
from kam_math_kl_protocol import write_json
from kam_route_supervision_protocol import OBJECTIVES
from prepare_kam_evidence_loss import read
from summarize_kam_distant_ablation import continuous_interval, margin_panel
from summarize_kam_pretrained_endpoint_selection import family_difference


PROTOCOL = "kam-fixed-shortlist-group-mass-v1"
ARMS = ("reference", "bridge", "neighbor")


def summarize(work):
    fixture = work / "direct-route-position" / "manifest.json"
    locked = read(fixture)["fixture"]["8192"]["questions"]
    cases = [q for group in (False, True) for q in sorted((r for r in locked if r["anchored_foil"] == group),
                 key=lambda r: stable(PROTOCOL + r["id"]))[:32]]
    assert len(cases) == 64
    expected_ids = [r["id"] for r in cases]
    expect = [(r["id"], r["family"], order) for r in cases for order in (0, 1)]
    family, linked = (np.asarray([r[k] for r in cases]) for k in ("family", "anchored_foil"))
    raw, hashes, pilots = {}, {}, {}
    tags = tuple(product(SEEDS, OBJECTIVES))
    for seed, objective in tags:
        name = f"{seed}-{objective}"
        path = work / f"grouped-read-{name}.json"
        plain = work / f"position-eval-{name}.json"
        result, upstream = map(read, (path, plain))
        assert (result["protocol"], result["pilot"], result["seed"], result["objective"]) == (PROTOCOL, False, seed, objective)
        assert (result["layer"], result["width"], result["adapter_sha256"]) == (24, 8192, upstream["adapter_sha256"])
        assert (result["fixture_sha256"], result["matched_reference_sha256"]) == (digest(fixture), digest(plain))
        rows = result["reports"]
        assert [r["id"] for r in rows] == expected_ids and np.array_equal([r["linked"] for r in rows], linked)
        archive = upstream["positions"]["outcomes"]["8192"]["protected"]["shifted"]["retrieval"]
        ref = {(r["id"], r["expected"]): r["margin"] for r in archive}
        for q in rows:
            assert set(q["routes_preserved"]) == set(ARMS) and all(q["routes_preserved"].values())
            assert set(q["audits"]) == set(q["scores"]) == set(ARMS)
            assert all(r["margin"] == ref[q["id"], r["expected"]] for r in q["scores"]["reference"])
            audits = q["audits"]
            for label in ARMS:
                assert audits[label]["explicit_read_relative_rms"] <= .03
                assert audits[label]["matched_heads"] <= audits[label]["retained_bridge_heads"] <= 64
            assert audits["bridge"]["mean_added_mass_active_heads"] == audits["neighbor"]["mean_added_mass_active_heads"]
        margins = {label: margin_panel([r for q in rows for r in q["scores"][label]], expect, exact=True) for label in ARMS}
        raw[seed, objective] = margins, [q["audits"] for q in rows]
        hashes[path.stem] = digest(path)
        if seed == SEEDS[0]:
            pilot = work / f"grouped-read-{name}-pilot.json"
            test = read(pilot)
            assert test["matched_reference_sha256"] == digest(plain) and test["pilot"] is True
            assert [q["id"] for q in test["reports"]] == expected_ids[:4] + expected_ids[32:36]
            assert all(all(q["routes_preserved"].values()) for q in test["reports"])
            pilots[pilot.stem] = digest(pilot)
            hashes[pilot.stem] = digest(pilot)

    results = {}
    for objective in OBJECTIVES:
        panels = {arm: np.stack([raw[s, objective][0][arm] for s in SEEDS]) for arm in ARMS}
        local = [raw[s, objective][1] for s in SEEDS]
        coverage = np.asarray([[r["reference"]["matched_heads"] for r in run] for run in local])
        active = coverage > 0
        groups = {"all": np.ones_like(linked), "linked": linked, "unlinked": ~linked}
        compared = {}
        for label, keep in groups.items():
            values = {name: score[:, keep] for name, score in panels.items()}
            contrast = {f"{a}_minus_{b}": {
                "signed_margin": continuous_interval(values[a] - values[b], family[keep]),
                "accuracy": family_difference(values[a] > 0, values[b] > 0, family[keep])}
                for a, b in (("bridge", "neighbor"), ("bridge", "reference"), ("neighbor", "reference"))}
            compared[label] = {"accuracy": {k: float((v > 0).mean()) for k, v in values.items()}, "contrasts": contrast}
        exposure = {"mean_matched_head_count": float(coverage.mean()), "at_least_one_head_fraction": float(active.mean()),
                    "max_relative_rms": max(r["reference"]["explicit_read_relative_rms"] for run in local for r in run),
                    "matched_head_weighted_mean_added_mass": sum(r["reference"]["mean_added_mass_active_heads"] *
                        r["reference"]["matched_heads"] for run in local for r in run) / int(coverage.sum())}
        if active.any():
            paired = panels["bridge"] - panels["neighbor"]
            exposure["bridge_minus_neighbor_margin_given_head_by_seed"] = [
                float(v[m].mean()) if m.any() else None for v, m in zip(paired, active, strict=True)]
        results[objective] = {"outcomes": compared, "exposure": exposure}
    return {"protocol": PROTOCOL, "fixture_sha256": digest(fixture), "raw_sha256": hashes,
            "pilot_sha256": pilots, "questions": len(cases), "outcomes": results}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("work", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    write_json(args.output, summarize(args.work))
