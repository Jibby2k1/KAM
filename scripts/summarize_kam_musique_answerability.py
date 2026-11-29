#!/usr/bin/env python3
"""Score evidence detection on both native versions of every MuSiQue question."""
import argparse
from pathlib import Path

import numpy as np

from kam_adapter_preservation import SEEDS, digest
from kam_math_kl_protocol import write_json
from prepare_kam_evidence_loss import read
from prepare_kam_musique_answerability import CLASSES, DEPTHS, MINIMUM, PROTOCOL, WIDTHS
from summarize_kam_distant_ablation import continuous_interval, margin_panel
from summarize_kam_pretrained_endpoint_selection import family_difference

OBJECTIVES = ("control", "evidence")


def answerability(margins):
    # Both stored columns are signed toward their respective correct decisions.
    present, missing = margins.transpose(2, 0, 1)
    correct_present, correct_missing = present > 0, missing > 0
    same_question = present + missing
    all_questions = present[:, :, None] + missing[:, None, :]
    return {"accuracy_present": float(correct_present.mean()), "accuracy_missing": float(correct_missing.mean()),
            "balanced_accuracy": float((correct_present.mean()+correct_missing.mean())/2),
            "both_versions_correct": float((correct_present & correct_missing).mean()),
            "matched_question_ranking": float(((same_question > 0)+.5*(same_question == 0)).mean()),
            "answerability_auroc_by_seed": ((all_questions > 0)+.5*(all_questions == 0)).mean(axis=(1,2)).tolist()}


def summarize(work):
    spec_path = work / "musique-native-answerability" / "manifest.json"
    spec = read(spec_path)
    assert spec["protocol"] == PROTOCOL and spec["publisher_split"] == "train"
    rows = spec["cases"]
    expect = [(r["id"]+"@"+label, r["family"], o) for r in rows for label in CLASSES for o in (0,1)]
    family, depth = (np.array([r[k] for r in rows]) for k in ("family", "depth"))
    sizes = {d: int((depth == d).sum()) for d in DEPTHS}
    assert min(sizes.values()) >= MINIMUM and len(set(sizes.values())) == 1
    assert len(rows) == len({r["id"] for r in rows})
    for row in rows:
        docs = row["native_document_ids"]
        assert len(docs["present"]) == len(docs["missing"]) == 20
        supports = row["support_ids"]
        assert set(supports) <= set(docs["present"])
        assert set(supports) - set(docs["missing"]) == {supports[row["removed_step"]]}
        assert set(row["supplemental_ids"]).isdisjoint(docs["present"] + docs["missing"])
        assert row["shared_native_documents"] == len(set(docs["present"]) & set(docs["missing"]))
    raw, hashes = {}, {}
    for seed in SEEDS:
        for objective in OBJECTIVES:
            name = f"{seed}-protected-{objective}"
            p = work / f"musique-native-answerability-{name}.json"
            core = work / f"eval-{name}.json"
            a, b = read(p), read(core)
            assert (a["protocol"], a["seed"], a["objective"]) == (PROTOCOL, seed, objective)
            assert a["fixture_sha256"] == digest(spec_path) and a["core_eval_sha256"] == digest(core)
            assert a["adapter_sha256"] == b["updated_adapter_sha256"] and a["gpu"] == b["gpu"]
            raw[seed, objective] = a["outcomes"]
            hashes[p.stem] = digest(p)
    report = {}
    for width in map(str, WIDTHS):
        report[width] = {}
        for mode in ("flash", "protected"):
            score = {a: np.stack([margin_panel(raw[s,a][width][mode], expect, exact=True).reshape(len(rows),2)
                                  for s in SEEDS]) for a in OBJECTIVES}
            groups = {"all": np.ones(len(rows), dtype=bool)} | {str(d): depth == d for d in DEPTHS}
            by_group = {}
            for group, keep in groups.items():
                c, e = (score[a][:,keep] for a in OBJECTIVES)
                correct = (e > 0).astype(np.int8) - (c > 0).astype(np.int8)
                result = {a: answerability(v[:,keep]) for a,v in score.items()}
                result["paired_effect"] = {"balanced_accuracy": continuous_interval(correct.mean(-1), family[keep]),
                    "both_versions_correct": family_difference((e > 0).all(-1), (c > 0).all(-1), family[keep]),
                    "accuracy_present": continuous_interval(correct[...,0], family[keep]),
                    "accuracy_missing": continuous_interval(correct[...,1], family[keep])}
                by_group[group] = result
            report[width][mode] = by_group
    return {"protocol": PROTOCOL, "fixture_sha256": digest(spec_path), "raw_sha256": hashes,
            "questions_by_depth": sizes, "outcomes": report}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("work", type=Path)
    parser.add_argument("output", type=Path)
    a = parser.parse_args()
    write_json(a.output, summarize(a.work))
