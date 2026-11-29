#!/usr/bin/env python3
"""Replay live second-pass latency, forward counts and numerical agreement."""
import argparse
from pathlib import Path

import numpy as np

from kam_adapter_preservation import SEEDS, digest
from kam_evidence_second_pass_protocol import MODES, PROTOCOL, RUNS, WIDTH, choose
from kam_math_kl_protocol import write_json
from prepare_kam_evidence_loss import read


def standard_metrics(wall):
    return {"median_wall_ms": float(np.median(wall)), "p95_wall_ms": float(np.quantile(wall, .95)),
            "mean_wall_ms": float(np.mean(wall)), "requests_per_second_at_one_concurrent": float(1000 / np.mean(wall))}


def summarize(work):
    fixture = work / "replication-manifest.json"
    calibration = work / "second-pass-calibration.json"
    panel, scalars = map(read, (fixture, calibration))
    assignment = choose(panel["questions"])
    cohort = {r["id"]: r["anchored_foil"] for r in panel["questions"]}
    raw, outcomes = {}, {}
    for seed, arm in RUNS:
        reports = {}
        name = f"{seed}-{arm}-evidence"
        core_path = work / f"eval-{name}.json"
        core = read(core_path)
        expected = core["outcomes"][str(WIDTH)][arm]["fresh_hotpot"]
        margins = {(r["id"], r["expected"]): r["margin"] for r in expected}
        assert len(margins) == 512
        path = work / f"second-pass-timing-{seed}-{arm}.json"
        report = read(path)
        assert (report["protocol"], report["seed"], report["arm"], report["width"]) == (PROTOCOL, seed, arm, WIDTH)
        assert report["gpu"] == core["gpu"] and report["adapter_sha256"] == core["updated_adapter_sha256"]
        assert (report["core_eval_sha256"], report["fixture_sha256"], report["calibration_sha256"]) == tuple(map(digest, (core_path, fixture, calibration)))
        cell = scalars["offsets"][str(WIDTH)][f"{arm}-evidence_{arm}"]
        j = SEEDS.index(seed)
        assert report["offset"] == cell["offsets_by_seed"][j]
        assert report["threshold"] == cell["margin_thresholds_by_seed"]["0.25"][j]
        panel_results = report["observations"]
        assert [(r["id"], r["first_order"]) for r in panel_results] == assignment
        assert all(r["linked"] == cohort[r["id"]] for r in panel_results)
        for mode in MODES:
            timings, agrees, route_agrees, diff, extra = [], [], [], [], []
            for item in panel_results:
                question, first = item["id"], item["first_order"]
                shot = item["policies"][mode]
                ex = (mode in ("mirror-serial", "mirror-batched") or
                      (mode == "gated" and abs(item["policies"]["single"]["decision"]) <= report["threshold"]))
                assert shot["second_pass"] == ex and len(shot["raw_margins"]) == 1 + ex
                if ex:
                    prediction = shot["raw_margins"][1] - shot["raw_margins"][0]
                else:
                    prediction = shot["raw_margins"][0] - report["offset"]
                archived_first = margins[question, first] - report["offset"]
                archive_fallback = mode in ("mirror-serial", "mirror-batched") or (
                    mode == "gated" and abs(archived_first) <= report["threshold"])
                exact = margins[question, 1] - margins[question, 0] if archive_fallback else archived_first
                assert shot["decision"] == prediction
                assert len(shot["wall_ms"]) == 3 and np.isfinite(shot["wall_ms"]).all()
                assert min(shot["wall_ms"]) > 0.
                timings.append(float(np.median(shot["wall_ms"])))
                outcome = np.sign(prediction) if ex or first == 1 else -np.sign(prediction)
                expected_sign = np.sign(exact) if archive_fallback or first == 1 else -np.sign(exact)
                agrees.append(outcome == expected_sign)
                route_agrees.append(ex == archive_fallback)
                diff.append(abs(prediction-exact))
                extra.append(ex)
            reports[mode] = standard_metrics(timings) | {
                "mean_forward_count": float(1. + np.mean(extra)), "decision_agreement_with_batched_logits": int(sum(agrees)),
                "gate_agreement_with_batched_logits": int(sum(route_agrees)),
                "max_abs_decision_score_delta": max(diff), "requests": len(timings), "per_request_median_ms": timings}
        outcomes[f"{seed}-{arm}"] = reports
        raw[path.stem] = digest(path)
    combined = {}
    for arm in ("flash", "protected"):
        summary = {}
        for mode in MODES:
            cells = [outcomes[f"{s}-{arm}"][mode] for s in SEEDS]
            series = [x for q in cells for x in q["per_request_median_ms"]]
            summary[mode] = standard_metrics(series) | {
                "requests": len(series), "agreement_with_batched_logits": sum(r["decision_agreement_with_batched_logits"] for r in cells),
                "gate_agreement_with_batched_logits": sum(r["gate_agreement_with_batched_logits"] for r in cells),
                "mean_forward_count": float(np.mean([r["mean_forward_count"] for r in cells]))}
        combined[arm] = summary
    return {"protocol": PROTOCOL, "fixture_sha256": digest(fixture), "raw_sha256": raw, "calibration_sha256": digest(calibration),
            "by_run": outcomes, "aggregate": combined}


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("work", type=Path)
    cli.add_argument("output", type=Path)
    a = cli.parse_args()
    write_json(a.output, summarize(a.work))
