#!/usr/bin/env python3
"""Replay fixed effects and mechanism checks on the disjoint MuSiQue challenge."""
import argparse
from pathlib import Path

import numpy as np

from kam_adapter_preservation import SEEDS, digest
from kam_math_kl_protocol import write_json
from prepare_kam_evidence_loss import read
from prepare_kam_musique_lexical_challenge import GROUPS, LENGTHS, PROTOCOL
from summarize_kam_distant_ablation import continuous_interval, margin_panel
from summarize_kam_pretrained_endpoint_selection import family_difference

EDITS = ("original", "earlier", "background")
TREATMENTS = ("control", "evidence")


def summarize(work):
    manifest_path = work / "musique-lexical-challenge-train-v2" / "manifest.json"
    fixture = read(manifest_path)
    assert fixture["protocol"] == PROTOCOL and fixture["publisher_split"] == "train"
    assert fixture["endpoint_training_sha256"] == digest(work / "evidence-manifest.json")
    fit = read(work / "evidence-manifest.json")
    train_ids = {r["id"] for r in fit["questions"]}
    train_docs = {d for r in fit["questions"] for d in (*r["support_ids"], r["foil_id"], *r["filler_ids"])}
    raw, hashes = {}, {}
    for seed in SEEDS:
        for arm in TREATMENTS:
            cell = f"{seed}-protected-{arm}"
            core = work / f"eval-{cell}.json"
            path = work / f"mu-lexical-eval-{cell}.json"
            result, base = map(read, (path, core))
            assert (result["protocol"], result["seed"], result["objective"]) == (PROTOCOL, seed, arm)
            assert result["fixture_sha256"] == digest(manifest_path) and result["core_eval_sha256"] == digest(core)
            assert result["adapter_sha256"] == base["updated_adapter_sha256"] and result["gpu"] == base["gpu"]
            raw[seed, arm] = result["outcomes"]
            hashes[path.stem] = digest(path)
    report, intact_effects = {}, {}
    old_order = None
    for width in map(str, LENGTHS):
        rows = fixture["fixture"][width]["questions"]
        family = np.array([r["family"] for r in rows])
        old = [(r["id"], r["family"], r["depth"], r["anchored_foil"]) for r in rows]
        assert old_order is None or old_order == old
        old_order = old
        assert len({r["id"] for r in rows}) == len(rows) == 2 * sum(fixture["count_per_link_by_depth"].values())
        assert train_ids.isdisjoint(r["id"] for r in rows)
        for r in rows:
            assert train_docs.isdisjoint((*r["premise_source_ids"], *r["support_ids"], r["foil_id"], *r["filler_ids"]))
        expected = [(r["id"], r["family"], o) for r in rows for o in (0,1)]
        heads = {}
        for policy in ("flash", "protected"):
            values = {(name, edit): np.stack([margin_panel(raw[s, name][width][policy][edit], expected, exact=True)
                                             for s in SEEDS]) for name in TREATMENTS for edit in EDITS}
            selected = {f"{depth}hop-{'linked' if link else 'unlinked'}":
                        np.array([r["depth"] == depth and r["anchored_foil"] == link for r in rows]) for depth, link in GROUPS
                        if str(depth) in fixture["count_per_link_by_depth"]}
            assert all(keep.sum() == fixture["count_per_link_by_depth"][key.split("hop")[0]] for key, keep in selected.items())
            selected["all"] = np.ones(len(rows), dtype=bool)
            outcomes = {}
            for cohort, keep in selected.items():
                a = {k: v[:, keep] for k, v in values.items()}
                acc = {k: (v > 0).astype(np.int8) for k, v in a.items()}
                lexical = {key: float(np.mean([r["lexical_margins"][key] > 0 for r, yes in zip(rows, keep, strict=True) if yes]))
                           for key in ("shape", "question", "earlier")}
                e, c = TREATMENTS[1], TREATMENTS[0]
                effect = {edit: family_difference(acc[e, edit], acc[c, edit], family[keep]) for edit in EDITS}
                intervention = {n: a[n, "background"] - a[n, "earlier"] for n in TREATMENTS}
                removed = {n: acc[n, "background"] - acc[n, "earlier"] for n in TREATMENTS}
                outcomes[cohort] = {"questions": int(keep.sum()), "lexical": lexical,
                    "accuracy": {f"{x}-{y}": float(v.mean()) for (x, y), v in acc.items()},
                    "accuracy_effects": effect,
                    "sensitivity_accuracy": family_difference(removed[e], removed[c], family[keep]),
                    "sensitivity_margin": continuous_interval(intervention[e] - intervention[c], family[keep])}
            heads[policy] = outcomes
            intact_effects[width, policy] = (values["evidence", "original"] > 0).astype(np.int8) - (
                values["control", "original"] > 0).astype(np.int8)
        report[width] = heads
    width_effects = {policy: family_difference(intact_effects["8192", policy], intact_effects["4096", policy], family)
                     for policy in ("flash", "protected")}
    reader_effects = {width: family_difference(intact_effects[width, "flash"], intact_effects[width, "protected"], family)
                      for width in map(str, LENGTHS)}
    return {"protocol": PROTOCOL, "fixture_sha256": digest(manifest_path), "raw_sha256": hashes, "outcomes": report,
            "exploratory_paired_width_interaction": width_effects, "exploratory_paired_reader_interaction": reader_effects}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("work", "output"):
        parser.add_argument(arg, type=Path)
    a = parser.parse_args()
    write_json(a.output, summarize(a.work))
