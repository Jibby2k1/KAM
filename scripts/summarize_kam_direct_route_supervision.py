#!/usr/bin/env python3
"""Replay direct-routing supervision, bridge coverage and independent 2Wiki retrieval."""
import argparse
import math
from pathlib import Path

import numpy as np

from kam_adapter_preservation import SEEDS, digest
from kam_math_kl_protocol import write_json
from kam_route_supervision_protocol import DIRECT_PROTOCOL as PROTOCOL, LAYERS, OBJECTIVES, ROUTE_WEIGHT
from prepare_kam_evidence_loss import read
from summarize_kam_block_shortlist import score_matrix
from summarize_kam_distant_ablation import continuous_interval
from summarize_kam_evidence_loss import STEPS, WIDTHS, replay_panel
from summarize_kam_evidence_pins import retrieval_summary
from summarize_kam_live_token_factorial import estimate


def document_ids(cases):
    return {i for r in cases for i in (*r["support_ids"], r["foil_id"], *r["filler_ids"])}


def matched_receipts(work, fit, transfer, holdout, labels):
    matches = ("gpu", "seed", "training_manifest_sha256", "evidence_manifest_sha256", "bridge_sha256",
               "teacher_sha256", "source_checkpoint_sha256", "initial_adapter_sha256", "exposure_sha256",
               "evidence_exposure_sha256", "steps", "parameters", "peak_lr", "lm_kl", "endpoint_weight", "training_width")
    hashes, results, training = {}, {}, {}
    for seed in SEEDS:
        reference = read(work / f"train-{seed}-protected-evidence.json")
        pairs = []
        for arm in OBJECTIVES:
            path = work / f"direct-train-{seed}-{arm}.json"
            ev = work / f"direct-eval-{seed}-{arm}.json"
            tr, res = map(read, (path, ev))
            assert (tr["protocol"], tr["objective"], tr["seed"], tr["gpu"]) == (PROTOCOL, arm, seed, reference["gpu"])
            assert (tr["training_width"], tr["steps"], tr["lm_kl"], tr["endpoint_weight"]) == (4096, STEPS, .5, .25)
            assert all(tr[k] == reference[k] for k in ("source_checkpoint_sha256", "initial_adapter_sha256",
                "exposure_sha256", "evidence_exposure_sha256", "teacher_sha256", "training_manifest_sha256"))
            assert tr["route_weight"] == (ROUTE_WEIGHT if arm == OBJECTIVES[1] else 0.)
            assert tr["evidence_manifest_sha256"] == digest(fit) and tr["bridge_sha256"] == digest(work / "bridge-block-audit.json")
            assert all(tr[k] == res[k] for k in (*matches, "objective", "route_weight", "adapter_sha256"))
            assert (res["transfer_sha256"], res["holdout_sha256"], res["labels_sha256"]) == tuple(map(digest, (transfer, holdout, labels)))
            assert [r["step"] for r in tr["history"]] == [1, 3, 8, 16, 32, 64, 96, STEPS]
            assert all(math.isfinite(v) for row in tr["history"] for v in row.values())
            assert all(r["grad_norm"] > 0 and r["route"] >= 0 for r in tr["history"])
            assert tr["parameter_sha256"] != tr["initial_adapter_sha256"] and tr["history"][-1]["seconds"] > 0
            training[f"{seed}-{arm}"] = {"seconds": tr["history"][-1]["seconds"], "peak_bytes": tr["peak_bytes"],
                "route_loss_first_step": tr["history"][0]["route"], "route_loss_last_step": tr["history"][-1]["route"],
                "exact_parameter_match_to_original_endpoint": tr["parameter_sha256"] == reference["parameter_sha256"]}
            pairs.append(tr)
            results[seed, arm] = res["outcomes"]
            hashes.update({p.stem: digest(p) for p in (path, ev)})
        for field in matches:
            assert pairs[0][field] == pairs[1][field], (seed, field)
        assert pairs[0]["parameter_sha256"] != pairs[1]["parameter_sha256"]
    return hashes, results, training


def summarize(work):
    holdout, labels = (work / "direct-route-holdout" / name for name in ("twowiki-manifest.json", "bridge-targets.json"))
    training_path, transfer, previous_path = (work / n for n in ("evidence-manifest.json", "transfer-manifest.json", "twowiki-manifest.json"))
    fixture, target_meta, training, language, previous = map(read, (holdout, labels, training_path, transfer, previous_path))
    assert fixture["training_manifest_sha256"] == digest(training_path) and fixture["previous_fixture_sha256"] == digest(previous_path)
    assert fixture["disjoint_doc_audit_sha256"] == digest(work / "evidence-train-documents.json")
    assert target_meta["manifest_sha256"] == digest(holdout) and target_meta["protocol"] == PROTOCOL
    fit_ids = {r["id"] for r in training["questions"]}
    fit_docs = document_ids(training["questions"])
    forbidden = [r for d in previous["fixture"].values() for r in d["questions"]]
    fit_ids |= {r["id"] for r in forbidden}
    fit_docs |= document_ids(forbidden)
    books = [b["id"] for b in language["pg19"]]
    hashes, raw, train = matched_receipts(work, training_path, transfer, holdout, labels)
    targets = target_meta["targets"]
    outcomes = {}
    for width in WIDTHS:
        questions = fixture["fixture"][width]["questions"]
        ids = [r["id"] for r in questions]
        assert len(ids) == len(targets) == len(set(ids)) == 128 and fit_ids.isdisjoint(ids)
        assert fit_docs.isdisjoint(document_ids(questions))
        assert sum(r["anchored_foil"] for r in questions) == 64
        assert all(targets[r["id"]]["linked"] == r["anchored_foil"] for r in questions)
        eligible = [q for q in ids if any(b > 0 for b in targets[q]["blocks"])]
        keep = [r for r in questions if r["id"] in eligible]
        frozen_labels = [(r["id"], r["family"], order) for r in questions for order in (0, 1)]
        cells, hits = {}, {}
        for inference in ("flash", "protected"):
            rel, nll = {}, {}
            for arm in OBJECTIVES:
                panel = [raw[seed, arm][width][inference] for seed in SEEDS]
                rel[arm] = replay_panel([r["retrieval"] for r in panel], questions)[0]
                nll[arm] = np.stack([score_matrix(r, books, frozen_labels, windows=1)[0] for r in panel])
                if inference == "protected":
                    for row in panel:
                        assert [v["id"] for v in row["bridge_hits"]] == eligible
                    hits[arm] = np.array([[[v["layer_head_hit_fraction"][str(i)] for i in LAYERS]
                                           for v in r["bridge_hits"]] for r in panel])
                    assert np.isfinite(hits[arm]).all() and ((0 <= hits[arm]) & (hits[arm] <= 1)).all()
                else:
                    assert all(not r["bridge_hits"] for r in panel)
            cells[inference] = {"retrieval": retrieval_summary(rel, questions, ((OBJECTIVES[1], OBJECTIVES[0]),)),
                "perplexity": {key: math.exp(float(value.mean())) for key, value in nll.items()},
                "nll_difference": estimate(nll[OBJECTIVES[1]] - nll[OBJECTIVES[0]])}
        coverage = {}
        for cohort, linked in (("all", None), ("linked", True), ("unlinked", False)):
            mask = np.array([linked is None or r["anchored_foil"] == linked for r in keep])
            families = [r["family"] for r, use in zip(keep, mask, strict=True) if use]
            if families:
                a, b = (hits[arm][:, mask, :] for arm in OBJECTIVES)
                coverage[cohort] = {"questions": len(families), "control_mean": float(a.mean()), "route_loss_mean": float(b.mean()),
                    "effect": continuous_interval((b-a).mean(axis=-1), families),
                    "effect_by_layer": {str(i): continuous_interval(b[..., j]-a[..., j], families) for j, i in enumerate(LAYERS)}}
        outcomes[width] = {"inference": cells, "eligible_bridge_hit_rate": coverage}
    return {"protocol": PROTOCOL, "training": train, "raw_sha256": hashes, "holdout_sha256": digest(holdout), "outcomes": outcomes}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("work", type=Path)
    parser.add_argument("output", type=Path)
    a = parser.parse_args()
    write_json(a.output, summarize(a.work))
