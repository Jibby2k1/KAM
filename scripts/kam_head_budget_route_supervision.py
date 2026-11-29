#!/usr/bin/env python3
"""Run the matched dose and supervised-head count comparison."""
import argparse
from pathlib import Path

import torch

from eval_kam_long_sparse import retrieval_score
from kam_adapter_preservation import digest
from kam_direct_route_supervision import HEAD_BUDGET_RUNS, RUNS, load_updated, score_2wiki, train
from kam_live_token_factorial import GPU
from kam_math_kl_protocol import write_json
from kam_route_supervision_protocol import HEAD_BUDGET_PROTOCOL
from prepare_kam_evidence_loss import read
from prepare_kam_musique_lexical_challenge import LENGTHS, PROTOCOL as MUSIQUE_PROTOCOL

EVAL_RUNS = (*HEAD_BUDGET_RUNS, *RUNS)


@torch.inference_mode()
def score_musique(work, identity, model, stack, projection, attention):
    holdout = work / "musique-lexical-challenge-train-v2"
    manifest = holdout / "manifest.json"
    fixture = read(manifest)
    assert fixture["protocol"] == MUSIQUE_PROTOCOL and fixture["count_per_link_by_depth"] == {"2": 64}
    assert fixture["endpoint_training_sha256"] == identity["evidence_manifest_sha256"]
    result = {}
    attention.positives = None
    with attention.installed():
        for width in LENGTHS:
            prompts = holdout / f"challenge-{width}.json"
            spec = fixture["fixture"][str(width)]
            assert spec["sha256"] == digest(prompts)
            pairs = read(prompts)["original"]
            expected = [(row["id"], order) for row in spec["questions"] for order in (0, 1)]
            assert [(row["id"], row["expected"]) for row in pairs] == expected
            by_policy = {}
            for policy in ("flash", "protected"):
                attention.mode = policy
                by_policy[policy] = retrieval_score(model, stack, projection, {"retrieval": pairs}, context=width)
            result[str(width)] = by_policy
    return {"fixture_sha256": digest(manifest), "outcomes": result}


def evaluate(root, source, work, index):
    assert torch.cuda.get_device_name() == GPU
    is_new = index < len(HEAD_BUDGET_RUNS)
    checkpoint_index = index if is_new else index - len(HEAD_BUDGET_RUNS)
    name, identity, adapter_sha, model, stack, projection, attention = load_updated(
        root, source, work, checkpoint_index, head_budget=is_new)
    musique = score_musique(work, identity, model, stack, projection, attention)
    if is_new:
        twowiki = score_2wiki(work, identity, model, stack, projection, attention)
    else:
        receipt = work / f"direct-eval-{name}.json"
        assert read(receipt)["adapter_sha256"] == adapter_sha
        twowiki = {"reused_eval_sha256": digest(receipt)}
    write_json(work / f"head-budget-eval-{name}.json", identity | {
        "protocol": HEAD_BUDGET_PROTOCOL, "adapter_sha256": adapter_sha, "mu": musique, "twowiki": twowiki})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("root", "source", "work"):
        parser.add_argument(arg, type=Path)
    parser.add_argument("mode", choices=("pilot", "train", "evaluate"))
    parser.add_argument("index", type=int)
    args = parser.parse_args()
    if args.mode == "evaluate":
        assert 0 <= args.index < len(EVAL_RUNS)
        evaluate(args.root, args.source, args.work, args.index)
    else:
        maximum = 3 if args.mode == "pilot" else len(HEAD_BUDGET_RUNS)
        assert 0 <= args.index < maximum
        train(args.root, args.source, args.work, args.index, pilot=args.mode == "pilot", head_budget=True)
