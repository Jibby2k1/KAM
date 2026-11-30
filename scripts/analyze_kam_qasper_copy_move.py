#!/usr/bin/env python3
"""Compare QASPER copy and move effects on their shared paper subset."""

import argparse
from pathlib import Path

import numpy as np

from audit_kam_natural_data import digest
from eval_kam_squad_answerability_transfer import article_ci
from kam_math_kl_protocol import write_json
from prepare_kam_qasper_sufficiency import SEEDS, read

TYPE = "kam-qasper-copy-move-replay-v1"
METRICS = ("answer_f1", "answer_em", "abstained")


def outcomes(work, summary, run):
    raw = read(summary)["raw_sha256"]
    fields = ("ids", "metrics") if run == "copy" else ("question_ids", "scores")
    result = {seed: {} for seed in SEEDS}
    for stem, expected in raw.items():
        path = work / f"{stem}.json"
        assert digest(path) == expected
        packet = read(path)
        target = result[packet["seed"]]
        for batch in packet["batches"]:
            for i, question in enumerate(batch[fields[0]]):
                assert question not in target
                target[question] = {arm: rows[fields[1]][i] for arm, rows in batch["arms"].items()}
    return result


def compose(copy_work, move_work, copy_summary, move_summary):
    c, m = (outcomes(w, p, key) for w, p, key in ((copy_work, copy_summary, "copy"), (move_work, move_summary, "move")))
    lock = copy_work / "qasper-copy-manifest.json"
    spec = read(lock)
    previous = move_work / "qasper-layout-manifest.json"
    assert spec["move_manifest_sha256"] == digest(previous)
    rows = spec["choice"]
    questions = [r["question_id"] for r in rows]
    groups = np.array([r["cohort"] for r in rows])
    papers = np.array([r["paper_id"] for r in rows])
    assert all(set(c[s]) == set(questions) and set(questions).issubset(m[s]) for s in SEEDS)
    supports = {"supported": groups != "native_unanswerable", "native": groups == "native_unanswerable"}

    def access(raw, arm, metric):
        return np.array([[raw[s][q][arm][metric] for q in questions] for s in SEEDS], dtype=float)

    outcomes_ = {}
    for label, add, take_out in (("bm25", "bm25-tail", "bm25-32"), ("uniform", "uniform-tail", "uniform-32")):
        results = {}
        for metric in METRICS:
            keep = supports["native"] if metric == "abstained" else supports["supported"]
            c0, m0 = access(c, "original", metric), access(m, "original-32", metric)
            only_copy, only_move = access(c, add, metric) - c0, access(m, take_out, metric) - m0
            results[metric] = {
                "copy_minus_its_original": article_ci(only_copy[:, keep], papers[keep]),
                "move_minus_its_original": article_ci(only_move[:, keep], papers[keep]),
                "difference_in_effects": article_ci((only_copy - only_move)[:, keep], papers[keep]),
                "original_score_pair_matches": int((c0[:, keep] == m0[:, keep]).sum()),
                "original_score_pairs": int(keep.sum()) * len(SEEDS),
            }
        outcomes_[label] = results
    return {"protocol": TYPE, "shared_papers": len(questions), "copy_summary_sha256": digest(copy_summary),
            "move_summary_sha256": digest(move_summary), "copy_manifest_sha256": digest(lock),
            "move_manifest_sha256": digest(previous), "analysis": outcomes_}


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for field in ("copy_work", "move_work", "copy_summary", "move_summary", "output"):
        p.add_argument(field, type=Path)
    args = p.parse_args()
    write_json(args.output, compose(args.copy_work, args.move_work, args.copy_summary, args.move_summary))
