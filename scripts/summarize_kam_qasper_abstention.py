#!/usr/bin/env python3
"""Freeze a single abstention threshold and replay it on a fresh QASPER panel."""

import argparse
import math
from pathlib import Path

import numpy as np

from audit_kam_natural_data import digest
from kam_math_kl_protocol import write_json
from prepare_kam_qasper_abstention import BATCH, BUCKET, DECODE_CAP, PANELS, PAPERS_PER_SHARD, PROTOCOL, READERS, SEEDS, WINDOW, read
from summarize_kam_qasper_open_answer import contrasts


NATIVE = "native_unanswerable"
CALIBRATED = "tail-32-calibrated"
DEV_MEAN_F1_LIMIT = .01
DEV_SEED_F1_LIMIT = .02
TEST_F1_LIMIT = .02
TEST_REJECTION_TARGET = .05
OUTCOMES = ("answer_f1", "answer_em", "abstained", "tokens", "cap")
RUNTIME = ("gpu", "torch", "triton", "transformers", "runtime_sha256", "manifest_sha256")


def panel(work, manifest, phase, choice=None):
    spec = read(manifest)
    assert spec["protocol"] == PROTOCOL and spec["panels"] == PANELS
    cases = spec["cases"][phase]
    assert len(cases) == 160 and len({r["paper_id"] for r in cases}) == len(cases)
    assert {key: sum(r["cohort"] == key for r in cases) for key in PANELS[phase]} == PANELS[phase]
    other = spec["cases"]["dev" if phase == "test" else "test"]
    for key in ("paper_id", "question_id", "question_surface_sha256", "input_sha256"):
        assert not {r[key] for r in cases} & {r[key] for r in other}
    manifest_sha = digest(manifest)
    threshold = read(choice)["threshold"] if choice is not None else None
    choice_hash = digest(choice) if choice is not None else None
    modes = (WINDOW,) if phase == "dev" else READERS
    hashes, runtime, all_rows = {"manifest": manifest_sha}, None, {}
    for seed_index, seed in enumerate(SEEDS):
        fit = work / f"answer-abstention-train-{seed}-answer_and_abstention.json"
        fit_hash = digest(fit)
        hashes[fit.stem] = fit_hash
        adapter_hash = read(fit)["adapter_sha256"]
        for shard, at in enumerate(range(0, len(cases), PAPERS_PER_SHARD)):
            expected = cases[at:at+PAPERS_PER_SHARD]
            path = work / f"{phase}-{seed}-{shard:02d}.json"
            hashes[path.stem] = digest(path)
            row = read(path)
            assert (row["protocol"], row["seed"], row["split"], row["shard"]) == (PROTOCOL, seed, phase, shard)
            assert row["manifest_sha256"] == manifest_sha
            assert row["fit_receipt_sha256"] == fit_hash and row["adapter_sha256"] == adapter_hash
            assert row["choice_sha256"] == choice_hash
            identity = {key: row[key] for key in RUNTIME}
            assert runtime is None or runtime == identity
            runtime = identity
            qids = [r["question_id"] for r in expected]
            assert [key for b in row["batches"] for key in b["question_ids"]] == qids
            assert [n for b in row["batches"] for n in b["prompt_tokens"]] == [r["input_tokens"] for r in expected]
            assert len(row["batches"]) == PAPERS_PER_SHARD // BATCH
            for j, batch in enumerate(row["batches"]):
                rotate = (at//BATCH+j+seed_index) % len(modes)
                assert tuple(batch["policy_order"]) == modes[rotate:] + modes[:rotate]
                assert len(batch["question_ids"]) == BATCH
                width = batch["buffer_width"]
                assert width % BUCKET == 0 and 0 <= width-max(batch["prompt_tokens"])-DECODE_CAP < BUCKET
                if j == 0:
                    assert batch["causal_checks"] == {mode: BATCH*128256 for mode in modes}
            seen = set()
            for r in row["records"]:
                assert set(r) == {"question_id", "policy", "margin", "empty", *OUTCOMES} | (
                    {"emit_canonical"} if choice and r["policy"] == WINDOW else set())
                pair = r["question_id"], r["policy"]
                assert pair not in seen and 0 <= r["answer_f1"] <= 1
                assert 0 <= r["tokens"] <= DECODE_CAP and r["cap"] == (r["tokens"] == DECODE_CAP)
                assert not r["abstained"] or not r["empty"]
                assert math.isfinite(r["margin"]) if r["policy"] == WINDOW else r["margin"] is None
                if choice and r["policy"] == WINDOW:
                    assert r["emit_canonical"] == (threshold is not None and r["margin"] >= threshold)
                seen.add(pair)
                all_rows[seed, *pair] = r
            assert seen == {(qid, mode) for qid in qids for mode in modes}
    matrix = {mode: {field: np.array([[all_rows[seed, r["question_id"], mode][field] for r in cases]
                                     for seed in SEEDS]) for field in (*OUTCOMES, "empty")}
              for mode in modes}
    margins = np.array([[all_rows[seed, r["question_id"], WINDOW]["margin"] for r in cases] for seed in SEEDS])
    return np.array([r["cohort"] for r in cases]), matrix, margins, hashes, runtime


def override(margins, cutoff):
    return np.zeros_like(margins, dtype=bool) if cutoff is None else margins >= cutoff


def sweep(base, margins, native, extra_cutoff=None):
    result = []
    cutoffs = set(np.unique(margins).tolist())
    if extra_cutoff is not None:
        cutoffs.add(extra_cutoff)
    for cutoff in (None, *sorted(cutoffs, reverse=True)):
        emit = override(margins, cutoff)
        answer_loss = (base["answer_f1"][:, ~native] * emit[:, ~native]).mean(axis=1)
        new = emit & ~base["abstained"]
        recovered = int(new[:, native].sum())
        result.append({"threshold": cutoff, "new_native_abstentions": recovered,
                       "new_supported_abstentions": int(new[:, ~native].sum()),
                       "supported_f1_loss": float(answer_loss.mean()), "supported_f1_loss_by_seed": answer_loss.tolist()})
    return result


def best(rows, mean_limit, seed_limit):
    eligible = [row for row in rows if row["supported_f1_loss"] <= mean_limit + 1e-12
                and max(row["supported_f1_loss_by_seed"]) <= seed_limit + 1e-12]
    return min(eligible, key=lambda r: (-r["new_native_abstentions"], r["supported_f1_loss"],
                                        r["new_supported_abstentions"],
                                        -r["threshold"] if r["threshold"] is not None else -float("inf")))


def lock(work, manifest):
    cohorts, scores, margins, hashes, runtime = panel(work, manifest, "dev")
    native = cohorts == NATIVE
    base = scores[WINDOW]
    rows = sweep(base, margins, native)
    decision = best(rows, DEV_MEAN_F1_LIMIT, DEV_SEED_F1_LIMIT)
    return {"protocol": PROTOCOL, "fit_panel": "dev", "raw_sha256": hashes, **runtime,
            "threshold": decision["threshold"], "choice": decision, "cutoffs": rows,
            "baseline_native_rate": float(base["abstained"][:, native].mean()),
            "baseline_supported_f1": float(base["answer_f1"][:, ~native].mean()),
            "dev_mean_f1_loss_limit": DEV_MEAN_F1_LIMIT, "dev_seed_f1_loss_limit": DEV_SEED_F1_LIMIT}


def calibrated(base, margins, threshold, native, marker_tokens):
    emit = override(margins, threshold)
    return {"abstained": emit | base["abstained"],
            "answer_f1": np.where(emit, native[None, :], base["answer_f1"]),
            "answer_em": np.where(emit, native[None, :], base["answer_em"]),
            "tokens": np.where(emit, marker_tokens, base["tokens"]),
            "cap": ~emit & base["cap"], "empty": ~emit & base["empty"]}


def summarize(work, manifest, choice):
    frozen = read(choice)
    assert frozen == lock(work, manifest)
    cohorts, data, margins, hashes, runtime = panel(work, manifest, "test", choice)
    assert all(frozen[key] == runtime[key] for key in RUNTIME)
    for key in hashes.keys() & frozen["raw_sha256"].keys():
        assert hashes[key] == frozen["raw_sha256"][key]
    hashes |= frozen["raw_sha256"] | {choice.stem: digest(choice)}
    native = cohorts == NATIVE
    base = data[WINDOW]
    data[CALIBRATED] = calibrated(base, margins, frozen["threshold"], native, len(read(manifest)["abstention_ids"]))
    assert np.all(data[CALIBRATED]["abstained"] >= base["abstained"])
    assert np.all(data[CALIBRATED]["answer_f1"][:, ~native] <= base["answer_f1"][:, ~native])
    results = {}
    for key, keep in (("all", np.ones_like(native)), ("supported", ~native), (NATIVE, native),
                      ("supported_single", cohorts == "supported_single"), ("supported_multi", cohorts == "supported_multi")):
        cells = {mode: {k: m[:, keep] for k, m in metrics.items()} for mode, metrics in data.items()}
        pairs = ((CALIBRATED, WINDOW), (CALIBRATED, "protected"), (CALIBRATED, "flash"),
                 (WINDOW, "protected"), (WINDOW, "flash"))
        results[key] = {"papers": int(keep.sum()),
                        "mean": {mode: {metric: float(m.mean()) for metric, m in totals.items()}
                                 for mode, totals in cells.items()},
                        "paired": {f"{a}_minus_{b}": {field: contrasts(cells[a][field].astype(float)-cells[b][field], cohorts[keep])
                                                         for field in ("answer_f1", "answer_em", "abstained")}
                                   for a, b in pairs}}
    comparison = f"{CALIBRATED}_minus_{WINDOW}"
    recovery = results[NATIVE]["paired"][comparison]["abstained"]
    f1 = results["supported"]["paired"][comparison]["answer_f1"]
    checks = {"native_gain_five_points": recovery["mean_delta"] >= TEST_REJECTION_TARGET,
              "native_gain_positive_lower_bound": recovery["paired_paper_bootstrap95_given_seeds"][0] > 0,
              "native_gain_two_positive_seeds": sum(p > 0 for p in recovery["by_seed"]) >= 2,
              "supported_f1_noninferiority": f1["paired_paper_bootstrap95_given_seeds"][0] >= -TEST_F1_LIMIT}
    hindsight = sweep(base, margins, native, frozen["threshold"])
    bounds = {str(limit): best(hindsight, limit, 1.) for limit in (0., DEV_MEAN_F1_LIMIT, TEST_F1_LIMIT)}
    return {"protocol": PROTOCOL, "threshold": frozen["threshold"], "raw_sha256": hashes, "runtime": runtime,
            "checks": checks, "passed": all(checks.values()), "test_supported_f1_loss_limit": TEST_F1_LIMIT,
            "test_native_rejection_target": TEST_REJECTION_TARGET, "scores": results,
            "diagnostic_retrospective_best_by_mean_f1_limit": bounds, "diagnostic_retrospective_sweep": hindsight}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("lock", "test"))
    for name in ("work", "manifest", "output"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--choice", type=Path)
    args = parser.parse_args()
    if args.mode == "lock":
        write_json(args.output, lock(args.work, args.manifest))
    else:
        assert args.choice is not None
        write_json(args.output, summarize(args.work, args.manifest, args.choice))
