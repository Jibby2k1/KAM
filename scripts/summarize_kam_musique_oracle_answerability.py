#!/usr/bin/env python3
"""Score exactly matched support deletions and paired positions."""
import argparse
from pathlib import Path

import numpy as np

from kam_adapter_preservation import SEEDS, digest
from kam_math_kl_protocol import write_json
from prepare_kam_evidence_loss import read
from prepare_kam_musique_answerability import CLASSES, DEPTHS, MINIMUM
from prepare_kam_musique_oracle_answerability import LAYOUTS, PROTOCOL
from summarize_kam_distant_ablation import continuous_interval, margin_panel
from summarize_kam_musique_answerability import OBJECTIVES, answerability


def rank_indicators(margins):
    scores = margins.sum(-1)
    return (scores > 0) + .5 * (scores == 0)


def summarize(work):
    manifest_path = work / "musique-oracle-answerability" / "manifest.json"
    manifest = read(manifest_path)
    parent = read(work / "musique-native-answerability" / "manifest.json")
    assert manifest["protocol"] == PROTOCOL and manifest["layouts"] == LAYOUTS
    assert manifest["parent_sha256"] == digest(work / "musique-native-answerability" / "manifest.json")
    assert manifest["evidence_training_sha256"] == parent["evidence_training_sha256"]
    cases = manifest["cases"]
    identities = {r["id"]: (r["family"], r["depth"], r["removed_step"]) for r in parent["cases"]}
    assert len(cases) == len({r["id"] for r in cases})
    assert all(identities[r["id"]] == (r["family"], r["depth"], r["removed_step"]) for r in cases)
    family, depth = (np.array([r[k] for r in cases]) for k in ("family", "depth"))
    counts = {d: int((depth == d).sum()) for d in DEPTHS}
    assert min(counts.values()) >= MINIMUM and len(set(counts.values())) == 1
    expect = [(r["id"]+"@"+label, r["family"], o) for r in cases for label in CLASSES for o in (0, 1)]
    raw, hashes = {}, {}
    for seed in SEEDS:
        for objective in OBJECTIVES:
            tag = f"{seed}-protected-{objective}"
            path = work / f"musique-oracle-answerability-{tag}.json"
            core_path = work / f"eval-{tag}.json"
            row, core = map(read, (path, core_path))
            assert (row["protocol"], row["seed"], row["objective"], row["fixture_sha256"]) == (
                PROTOCOL, seed, objective, digest(manifest_path))
            assert (row["core_eval_sha256"], row["gpu"], row["adapter_sha256"]) == (
                digest(core_path), core["gpu"], core["updated_adapter_sha256"])
            assert set(row["outcomes"]) == set(LAYOUTS)
            raw[seed, objective] = row["outcomes"]
            hashes[path.stem] = digest(path)
    groups = {"all": np.ones(len(cases), dtype=bool)} | {str(d): depth == d for d in DEPTHS}
    outputs = {}
    for mode in ("flash", "protected"):
        outputs[mode] = {}
        for objective in OBJECTIVES:
            scores = {layout: np.stack([margin_panel(raw[seed, objective][layout][mode], expect,
                exact=True).reshape(len(cases), 2) for seed in SEEDS]) for layout in LAYOUTS}
            rank = {layout: rank_indicators(panel) for layout, panel in scores.items()}
            per_group = {}
            for group, keep in groups.items():
                per_group[group] = {layout: answerability(values[:, keep]) | {
                    "ranking_vs_half": continuous_interval(rank[layout][:, keep] - .5, family[keep])}
                    for layout, values in scores.items()}
                per_group[group]["late_minus_early"] = {
                    "ranking": continuous_interval((rank["late"] - rank["early"])[:, keep], family[keep]),
                    "signed_margin": continuous_interval((scores["late"] - scores["early"]).sum(-1)[:, keep], family[keep])}
            outputs[mode][objective] = per_group
    primary = outputs["protected"]["evidence"]["all"]["late"]["ranking_vs_half"]
    decision = (primary["mean_delta"] >= .10 and primary["paired_family_bootstrap95_given_seeds"][0] > 0
                and sum(d > 0 for d in primary["by_seed"]) >= 2)
    return {"protocol": PROTOCOL, "fixture_sha256": digest(manifest_path), "raw_sha256": hashes,
            "questions_by_depth": counts, "primary_pass": decision, "outcomes": outputs}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("work", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    write_json(args.output, summarize(args.work))
