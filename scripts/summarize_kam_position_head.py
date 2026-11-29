#!/usr/bin/env python3
"""Audit position-by-head-count fits and the prespecified MuSiQue decisions."""
import argparse
from pathlib import Path

import numpy as np

from kam_adapter_preservation import SEEDS, digest
from kam_math_kl_protocol import write_json
from kam_route_supervision_protocol import HEAD_BUDGET_RECIPES, LAYERS, OBJECTIVES, POSITION_HEAD_PROTOCOL, POSITION_HEAD_RECIPES
from prepare_kam_evidence_loss import read
from prepare_kam_musique_route_transfer import OFFSET, PROTOCOL as EVAL_PROTOCOL
from summarize_kam_block_shortlist import score_matrix
from summarize_kam_distant_ablation import continuous_interval, margin_panel
from summarize_kam_pretrained_endpoint_selection import family_difference


RUNTIMES = ("protected", "flash")
MATCHED = ("source_checkpoint_sha256", "initial_adapter_sha256", "exposure_sha256", "teacher_sha256",
           "evidence_exposure_sha256", "position_plan_sha256", "training_manifest_sha256", "bridge_sha256")


def summarize(work):
    native_path = work / "musique-route-transfer" / "manifest.json"
    native = read(native_path)
    assert len(native["questions"]) == 64 and native["offsets"] == OFFSET
    wiki_path = work / "direct-route-holdout" / "twowiki-manifest.json"
    label_path = work / "direct-route-holdout" / "bridge-targets.json"
    pg_path = work / "transfer-manifest.json"
    wiki, pg = map(read, (wiki_path, pg_path))
    books = [r["id"] for r in pg["pg19"]]
    sforms = ("endpoint", "endpoint-and-route", *POSITION_HEAD_RECIPES)
    fresh, intact, hashes = {}, {}, {}
    for seed in SEEDS:
        reference = read(work / f"position-train-{seed}-endpoint.json")
        for name in sforms:
            is_new = name in POSITION_HEAD_RECIPES
            train = work / f"{'position-head' if is_new else 'position'}-train-{seed}-{name}.json"
            prefix = "varied-top4" if is_new else "varied"
            path = work / f"musique-route-transfer-{prefix}-{seed}-{name}.json"
            fit, result = map(read, (train, path))
            assert (result["protocol"], result["training_placement"], result["objective"]) == (EVAL_PROTOCOL, prefix, name)
            assert result["fit_receipt_sha256"] == digest(train) and result["fixture_sha256"] == digest(native_path)
            assert fit["adapter_sha256"] == result["adapter_sha256"]
            assert all(result[k] == fit[k] == reference[k] for k in MATCHED)
            if is_new:
                assert fit["protocol"] == POSITION_HEAD_PROTOCOL
                assert (fit["route_weight"], fit["auxiliary_query_head_budget"]) == HEAD_BUDGET_RECIPES[name]
                assert [r["step"] for r in fit["history"]] == [1, 3, 8, 16, 32, 64, 96, 128]
                holdout = result["intact"]
            else:
                earlier = work / f"position-eval-{seed}-{name}.json"
                companion = read(earlier)
                assert companion["adapter_sha256"] == fit["adapter_sha256"]
                holdout = companion["intact"]
                hashes[earlier.stem] = digest(earlier)
            fresh[seed, name] = result["outcomes"]
            intact[seed, name] = holdout
            hashes.update({p.stem: digest(p) for p in (train, path)})
        direct = work / f"direct-eval-{seed}-{OBJECTIVES[1]}.json"
        trimmed = work / f"head-budget-eval-{seed}-top4-high.json"
        trim_fit = work / f"head-budget-train-{seed}-top4-high.json"
        a, b, b_fit = map(read, (direct, trimmed, trim_fit))
        assert b["adapter_sha256"] == b_fit["adapter_sha256"]
        assert (b_fit["route_weight"], b_fit["auxiliary_query_head_budget"]) == HEAD_BUDGET_RECIPES["top4-high"]
        assert a["initial_adapter_sha256"] == b_fit["initial_adapter_sha256"] == reference["initial_adapter_sha256"]
        assert a["evidence_exposure_sha256"] == b_fit["evidence_exposure_sha256"] != reference["evidence_exposure_sha256"]
        intact[seed, "fixed-all"], intact[seed, "fixed-top4"] = a, b["twowiki"]
        hashes.update({p.stem: digest(p) for p in (direct, trimmed, trim_fit)})
    expected_intact = tuple(map(digest, (wiki_path, label_path, pg_path)))
    assert all((r["holdout_sha256"], r["labels_sha256"], r["transfer_sha256"]) == expected_intact for r in intact.values())

    mu_tables = {}
    questions = native["questions"]
    family = np.asarray([r["family"] for r in questions])
    linked = np.asarray([r["linked"] for r in questions])
    expected = [(r["id"], r["family"], o) for r in questions for o in (0, 1)]
    for mode in RUNTIMES:
        mu_tables[mode] = {}
        for location in OFFSET:
            scores, hits = {}, {}
            for name in sforms:
                panels = [fresh[seed, name][mode][location] for seed in SEEDS]
                scores[name] = np.stack([margin_panel(r["retrieval"], expected, exact=True) > 0 for r in panels])
                if mode == "protected":
                    rows = [r["route_hits"] for r in panels]
                    assert all([c["id"] for c in batch] == [q["id"] for q in questions] for batch in rows)
                    hits[name] = np.stack([[np.mean([c["fraction"][str(l)] for l in LAYERS]) for c in r] for r in rows])
                    assert ((0 <= hits[name]) & (hits[name] <= 1)).all()
            cohorts = {"all": np.ones_like(linked), "linked": linked, "unlinked": ~linked}
            summaries = {}
            for group, keep in cohorts.items():
                cell = {"accuracy": {a: float(x[:, keep].mean()) for a, x in scores.items()}}
                cell["accuracy_vs_varied_endpoint"] = {a: family_difference(scores[a][:, keep], scores[OBJECTIVES[0]][:, keep],
                    family[keep]) for a in POSITION_HEAD_RECIPES}
                if hits:
                    cell["bridge_hits"] = {a: float(x[:, keep].mean()) for a, x in hits.items()}
                    cell["hits_vs_varied_all"] = {a: continuous_interval((hits[a]-hits[OBJECTIVES[1]])[:, keep],
                        family[keep]) for a in POSITION_HEAD_RECIPES}
                summaries[group] = cell
            mu_tables[mode][location] = summaries

    wiki_tables = {}
    for width in ("4096", "8192"):
        cases = wiki["fixture"][width]["questions"]
        ids = [(r["id"], r["family"], o) for r in cases for o in (0, 1)]
        w_family = np.asarray([r["family"] for r in cases])
        wiki_tables[width] = {}
        for mode in RUNTIMES:
            matrix, perplexity = {}, {}
            for name in (*sforms, "fixed-all", "fixed-top4"):
                panels = [intact[s, name]["outcomes"][width][mode] for s in SEEDS]
                matrix[name] = np.stack([margin_panel(r["retrieval"], ids, exact=True) > 0 for r in panels]).astype(np.int8)
                perplexity[name] = float(np.exp(np.stack([score_matrix(r, books, ids, windows=1)[0] for r in panels]).mean()))
            interaction = matrix["top4-high"] - matrix[OBJECTIVES[1]] - (matrix["fixed-top4"]-matrix["fixed-all"])
            wiki_tables[width][mode] = {"mirror_accuracy": {name: float(m.mean()) for name, m in matrix.items()},
                "pg19_perplexity": perplexity, "position_by_head_interaction": continuous_interval(interaction, w_family)}

    primary = mu_tables["protected"]["far"]["all"]
    acc = primary["accuracy_vs_varied_endpoint"]["top4-high"]["paired_family_bootstrap95_given_seeds"][0]
    hit = primary["hits_vs_varied_all"]["top4-high"]["paired_family_bootstrap95_given_seeds"][0]
    return {"protocol": POSITION_HEAD_PROTOCOL, "raw_sha256": hashes, "native_fixture_sha256": digest(native_path),
            "decisions": {"coverage_noninferiority": hit > -.10, "endpoint_noninferiority": acc > -.05},
            "musique": mu_tables, "twowiki_pg19": wiki_tables}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("work", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    write_json(args.output, summarize(args.work))
