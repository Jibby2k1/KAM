#!/usr/bin/env python3
"""Replay the prespecified evidence-loss × training/inference attention comparison."""
import argparse
from itertools import product
import math
from pathlib import Path

import numpy as np

from kam_adapter_preservation import SEEDS, digest
from kam_math_kl_protocol import write_json
from prepare_kam_evidence_loss import LOSS_WEIGHT, PER_COHORT, PROTOCOL, read
from summarize_kam_block_shortlist import score_matrix
from summarize_kam_distant_ablation import continuous_interval, margin_panel
from summarize_kam_evidence_pins import retrieval_summary
from summarize_kam_live_token_factorial import estimate
from summarize_kam_pretrained_endpoint_selection import family_difference

ARMS = ("flash", "protected")
OBJECTIVES = ("control", "evidence")
WIDTHS = ("4096", "8192")
STEPS = 128


def effects(inference):
    return tuple((f"{mode}-evidence_{inference}", f"{mode}-control_{inference}") for mode in ARMS)


def mirrored_interaction(series, cases, comparisons):
    (f1, f0), (p1, p0) = comparisons
    names = (p1, p0, f1, f0)
    family = np.array([r["family"] for r in cases])
    linked = np.array([r["anchored_foil"] for r in cases], dtype=bool)
    result = {}
    for name, keep in (("all", np.ones_like(linked)), ("linked", linked), ("unlinked", ~linked)):
        if keep.any():
            a, b, c, d = (series[k][:, keep] for k in names)
            e, f, g, h = ((x > 0).astype(int) for x in (a, b, c, d))
            result[name] = {"accuracy": family_difference(e - f, g - h, family[keep]),
                            "margin": continuous_interval((a - b) - (c - d), family[keep])}
    return result


def replay_panel(records, cases):
    expected = [(r["id"], r["family"], order) for r in cases for order in (0, 1)]
    margins = np.stack([margin_panel(rows, expected, exact=True) for rows in records])
    flags = []
    for rows in records:
        assert all(row["correct"] == (row["margin"] != 0 and int(row["margin"] > 0) == row["expected"]) for row in rows)
        flags.append([row["correct"] for row in rows])
    return margins, np.asarray(flags).reshape(len(SEEDS), len(cases), 2).all(axis=-1)


def audit_fit(work, fit, training, fixture_hashes):
    match = ("protocol", "seed", "gpu", "training_manifest_sha256", "evidence_manifest_sha256",
             "teacher_sha256", "source_checkpoint_sha256", "initial_adapter_sha256", "parameters",
             "exposure_sha256", "evidence_exposure_sha256", "training_width", "steps", "kl", "peak_lr")
    hashes, receipts, records = {}, {}, {}
    for seed in SEEDS:
        seed_rows = []
        for arm, objective in product(ARMS, OBJECTIVES):
            name = f"{seed}-{arm}-{objective}"
            train, eval_path = [work / f"{kind}-{name}.json" for kind in ("train", "eval")]
            tr, ev = read(train), read(eval_path)
            signature = (PROTOCOL, seed, arm, objective, LOSS_WEIGHT if objective == "evidence" else 0.)
            for item in (tr, ev):
                assert tuple(item[key] for key in ("protocol", "seed", "training_arm", "objective", "evidence_weight")) == signature
                assert (item["training_manifest_sha256"], item["evidence_manifest_sha256"]) == (training, fit)
                assert (item["training_width"], item["steps"], item["kl"], item["peak_lr"]) == (4096, STEPS, .5, 8e-5)
            assert all(tr[k] == ev[k] for k in match)
            assert ev["updated_adapter_sha256"] == tr["adapter_sha256"] and ev["eval_manifest_sha256"] == fixture_hashes
            assert all(set(ev["outcomes"][width]) == set(ARMS) for width in WIDTHS)
            assert [r["step"] for r in tr["history"]] == [1, 3, 8, 16, 32, 64, 96, STEPS]
            assert all(math.isfinite(value) for row in tr["history"] for value in row.values())
            assert all(0 < row["preclip_norm"] and 0 <= row["evidence_ce"] for row in tr["history"])
            elapsed = tr["history"][-1]["seconds"]
            assert elapsed > 0 and tr["parameter_sha256"] != tr["initial_adapter_sha256"]
            tokens = tr["lm_input_tokens"] + tr["evidence_input_tokens"]
            assert (tr["lm_input_tokens"], tr["evidence_input_tokens"]) == (4096 * STEPS, 8192 * STEPS)
            receipts[name] = {k: tr[k] for k in (*match, "parameter_sha256", "peak_allocated_bytes", "adapter_sha256")}
            receipts[name] |= {"seconds": elapsed, "tokens_per_second": tokens / elapsed}
            seed_rows.append(tr)
            records[seed, arm, objective] = ev["outcomes"]
            hashes |= {train.stem: digest(train), eval_path.stem: digest(eval_path)}
        assert all(len({r[k] for r in seed_rows}) == 1 for k in match)
        assert len({r["parameter_sha256"] for r in seed_rows}) == len(seed_rows)
    assert len({r["gpu"] for r in receipts.values()}) == 1
    return receipts, records, hashes


def summarize(work, fit, pg_training, fixture_paths):
    manifest = read(fit)
    assert manifest["protocol"] == PROTOCOL and manifest["cohorts"] == {"True": PER_COHORT, "False": PER_COHORT}
    fixture_hashes = list(map(digest, fixture_paths))
    assert manifest["eval_manifest_sha256"] == fixture_hashes
    transfer, hotpot, replication = map(read, fixture_paths)
    holdouts = [panel["questions"] for data in (transfer, hotpot) for panel in data["fixture"].values()]
    holdouts.append(replication["questions"])
    test_ids = {r["id"] for group in holdouts for r in group}
    test_docs = {i for group in holdouts for r in group for i in (*r["support_ids"], r["foil_id"], *r["filler_ids"])}
    assert len(manifest["questions"]) == len({r["id"] for r in manifest["questions"]}) == STEPS
    for r in manifest["questions"]:
        assert r["id"] not in test_ids and test_docs.isdisjoint((*r["support_ids"], r["foil_id"], *r["filler_ids"]))
    books = [r["id"] for r in transfer["pg19"]]
    assert set(books).isdisjoint(r["id"] for r in read(pg_training)["books"])
    training, blocks, hashes = audit_fit(work, digest(fit), digest(pg_training), fixture_hashes)
    comparisons = tuple(c for m in ARMS for c in effects(m))
    outcomes = {}
    for width in WIDTHS:
        cases = {"musique": transfer["fixture"][width]["questions"], "hotpot": hotpot["fixture"][width]["questions"]}
        if width == "8192":
            cases["fresh_hotpot"] = replication["questions"]
        cells = {f"{arm}-{objective}_{inference}": [blocks[seed, arm, objective][width][inference] for seed in SEEDS]
                 for arm, objective, inference in product(ARMS, OBJECTIVES, ARMS)}
        m_labels = [(r["id"], r["family"], order) for r in cases["musique"] for order in (0, 1)]
        nll = {key: np.stack([score_matrix({"pg19": r["pg19"], "retrieval": r["musique"]}, books, m_labels, windows=1)[0]
                              for r in rows]) for key, rows in cells.items()}
        language = {"perplexity": {a: math.exp(r.mean()) for a, r in nll.items()},
                    "contrasts": {f"{a}_minus_{b}": estimate(nll[a] - nll[b]) for a, b in comparisons}}
        retrieval = {}
        for domain, questions in cases.items():
            pairs = {key: replay_panel([r[domain] for r in rows], questions) for key, rows in cells.items()}
            margins = {a: value[0] for a, value in pairs.items()}
            scores = retrieval_summary(margins, questions, comparisons)
            linked = np.array([r["anchored_foil"] for r in questions], dtype=bool)
            for cohort, keep in (("all", np.ones_like(linked)), ("linked", linked), ("unlinked", ~linked)):
                if keep.any():
                    for a, quality in scores[cohort]["quality"].items():
                        quality["both_orders_accuracy"] = float(pairs[a][1][:, keep].mean())
            retrieval[domain] = {"scores": scores, "interaction_by_inference": {
                m: mirrored_interaction(margins, questions, effects(m)) for m in ARMS}}
        outcomes[width] = {"language": language, "retrieval": retrieval}
    endpoints = outcomes["8192"]["retrieval"]["fresh_hotpot"]["scores"]["all"]
    primary = endpoints["paired"]["protected-evidence_protected_minus_protected-control_protected"]["mirrored"]
    checks = {"five_point_gain": primary["mean_delta"] >= .05,
              "interval_above_zero": primary["paired_family_bootstrap95_given_seeds"][0] > 0,
              "two_positive_seeds": sum(v > 0 for v in primary["delta_by_seed"]) >= 2}
    return {"protocol": PROTOCOL, "evidence_manifest_sha256": digest(fit), "raw_sha256": hashes, "training": training,
            "outcomes": outcomes, "primary": primary, "primary_checks": checks, "primary_passed": all(checks.values())}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("work", "evidence_manifest", "pg_training"):
        parser.add_argument(arg, type=Path)
    parser.add_argument("fixtures", type=Path, nargs=3, metavar="FIXTURE")
    parser.add_argument("output", type=Path)
    a = parser.parse_args()
    write_json(a.output, summarize(a.work, a.evidence_manifest, a.pg_training, a.fixtures))
