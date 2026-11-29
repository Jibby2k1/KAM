#!/usr/bin/env python3
"""Replay the paired route dose and supervised-head count comparison."""
import argparse
from pathlib import Path

import numpy as np

from kam_adapter_preservation import SEEDS, digest
from kam_math_kl_protocol import write_json
from kam_route_supervision_protocol import HEAD_BUDGET_PROTOCOL, HEAD_BUDGET_RECIPES, LAYERS, OBJECTIVES
from prepare_kam_evidence_loss import read
from summarize_kam_block_shortlist import score_matrix
from summarize_kam_distant_ablation import continuous_interval, margin_panel
from summarize_kam_pretrained_endpoint_selection import family_difference

ARMS = (*OBJECTIVES, *HEAD_BUDGET_RECIPES)


def matched_outcomes(work):
    reference_fields = ("source_checkpoint_sha256", "initial_adapter_sha256", "exposure_sha256",
                        "evidence_exposure_sha256", "teacher_sha256", "bridge_sha256", "endpoint_weight",
                        "lm_kl", "peak_lr", "training_manifest_sha256", "evidence_manifest_sha256", "gpu", "seed")
    mu, wiki, training, hashes = {}, {}, {}, {}
    for seed in SEEDS:
        reference = read(work / f"direct-train-{seed}-endpoint.json")
        for arm in ARMS:
            name = f"{seed}-{arm}"
            prefix = "head-budget" if arm in HEAD_BUDGET_RECIPES else "direct"
            train_path = work / f"{prefix}-train-{name}.json"
            eval_path = work / f"head-budget-eval-{name}.json"
            fit, evaluation = map(read, (train_path, eval_path))
            assert evaluation["protocol"] == HEAD_BUDGET_PROTOCOL and evaluation["objective"] == fit["objective"] == arm
            assert all(evaluation[k] == fit[k] == reference[k] for k in reference_fields)
            assert fit["adapter_sha256"] == evaluation["adapter_sha256"]
            assert [r["step"] for r in fit["history"]] == [1, 3, 8, 16, 32, 64, 96, 128]
            results = evaluation["twowiki"]
            if arm in HEAD_BUDGET_RECIPES:
                assert fit["protocol"] == HEAD_BUDGET_PROTOCOL
                assert (fit["route_weight"], fit["auxiliary_query_head_budget"]) == HEAD_BUDGET_RECIPES[arm]
            else:
                earlier = work / f"direct-eval-{name}.json"
                assert results["reused_eval_sha256"] == digest(earlier)
                hashes[earlier.stem] = digest(earlier)
                results = read(earlier)
                assert results["adapter_sha256"] == fit["adapter_sha256"]
            mu[seed, arm], wiki[seed, arm] = evaluation["mu"], results
            training[name] = {"peak_bytes": fit["peak_bytes"], "first": fit["history"][0], "last": fit["history"][-1]}
            hashes.update({p.stem: digest(p) for p in (train_path, eval_path)})
    return mu, wiki, training, hashes


def summarize(work):
    mu_path = work / "musique-lexical-challenge-train-v2" / "manifest.json"
    wiki_path = work / "direct-route-holdout" / "twowiki-manifest.json"
    target_path = work / "direct-route-holdout" / "bridge-targets.json"
    pg_path = work / "transfer-manifest.json"
    mu_meta, wiki_meta, labels, pg = map(read, (mu_path, wiki_path, target_path, pg_path))
    mu, wiki, training, hashes = matched_outcomes(work)
    books = [r["id"] for r in pg["pg19"]]
    assert labels["manifest_sha256"] == digest(wiki_path)
    assert all(r["fixture_sha256"] == digest(mu_path) for r in mu.values())
    assert all((r["holdout_sha256"], r["labels_sha256"], r["transfer_sha256"]) ==
               tuple(map(digest, (wiki_path, target_path, pg_path))) for r in wiki.values())
    rows = {}
    for width in ("4096", "8192"):
        for dataset, metadata in (("mu", mu_meta), ("twowiki", wiki_meta)):
            questions = metadata["fixture"][width]["questions"]
            families = np.array([q["family"] for q in questions])
            expected = [(q["id"], q["family"], order) for q in questions for order in (0, 1)]
            assert len(questions) == len({q["id"] for q in questions}) == 128
            for inference in ("flash", "protected"):
                def output(seed, arm):
                    return (mu if dataset == "mu" else wiki)[seed, arm]["outcomes"][width][inference]

                margins = {a: np.stack([margin_panel(output(s, a) if dataset == "mu" else output(s, a)["retrieval"],
                                                    expected, exact=True) for s in SEEDS]) for a in ARMS}
                correct = {a: (v > 0).astype(np.int8) for a, v in margins.items()}
                cell = {"accuracy": {a: float(v.mean()) for a, v in correct.items()}, "contrasts": {}}
                cohorts = {"all": np.ones(len(questions), dtype=bool),
                           "linked": np.array([q["anchored_foil"] for q in questions], dtype=bool)}
                cohorts["unlinked"] = ~cohorts["linked"]
                for cohort, mask in cohorts.items():
                    assert int(mask.sum()) == (128 if cohort == "all" else 64)
                    left = [*HEAD_BUDGET_RECIPES, OBJECTIVES[1]]
                    cell["contrasts"][cohort] = {f"{a}_vs_{ref}": family_difference(correct[a][:, mask],
                        correct[ref][:, mask], families[mask]) for a in left for ref in OBJECTIVES if a != ref}
                if dataset == "twowiki":
                    cell["pg19_ppl"] = {a: [float(np.exp(score_matrix(output(s, a), books, expected, windows=1)[0].mean()))
                                            for s in SEEDS] for a in ARMS}
                if dataset == "twowiki" and inference == "protected":
                    eligible = [q for q in questions if any(b > 0 for b in labels["targets"][q["id"]]["blocks"])]
                    hit_family = np.array([q["family"] for q in eligible])
                    hits = {}
                    for arm in ARMS:
                        panels = [output(s, arm)["bridge_hits"] for s in SEEDS]
                        assert all([r["id"] for r in p] == [q["id"] for q in eligible] for p in panels)
                        hits[arm] = np.array([[[r["layer_head_hit_fraction"][str(layer)] for layer in LAYERS]
                                              for r in p] for p in panels]).mean(axis=-1)
                        assert np.isfinite(hits[arm]).all() and ((0 <= hits[arm]) & (hits[arm] <= 1)).all()
                    cell["actual_hit_fraction"] = {a: float(v.mean()) for a, v in hits.items()}
                    cell["actual_hit_vs_endpoint"] = {a: continuous_interval(v - hits[OBJECTIVES[0]], hit_family)
                                                     for a, v in hits.items() if a != OBJECTIVES[0]}
                rows.setdefault(dataset, {}).setdefault(width, {})[inference] = cell
    return {"protocol": HEAD_BUDGET_PROTOCOL, "raw_sha256": hashes, "training": training, "outcomes": rows,
            "fixture_sha256": {"mu": digest(mu_path), "twowiki": digest(wiki_path), "pg19": digest(pg_path)}}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for argument in ("work", "output"):
        parser.add_argument(argument, type=Path)
    args = parser.parse_args()
    write_json(args.output, summarize(args.work))
