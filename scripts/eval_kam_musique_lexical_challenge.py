#!/usr/bin/env python3
"""Evaluate the frozen endpoint-adaptation checkpoints on the native lexical challenge."""
import argparse
from pathlib import Path

import torch

from eval_kam_evidence_loss_extensions import RUNS, load_checkpoint
from eval_kam_long_sparse import retrieval_score
from kam_adapter_preservation import digest
from kam_live_token_factorial import GPU
from kam_math_kl_protocol import write_json
from prepare_kam_evidence_loss import read
from prepare_kam_musique_lexical_challenge import LENGTHS, PROTOCOL

MODES = ("original", "earlier", "background")


@torch.inference_mode()
def evaluate(root, source, work, index):
    assert torch.cuda.get_device_name() == GPU
    name, ident, model, stack, projection, attention = load_checkpoint(root, source, work, index)
    holdout = work / "musique-lexical-challenge-train-v2"
    manifest = holdout / "manifest.json"
    fixture = read(manifest)
    assert fixture["protocol"] == PROTOCOL and fixture["publisher_split"] == "train"
    assert fixture["endpoint_training_sha256"] == digest(work / "evidence-manifest.json")
    results = {}
    with attention.installed():
        for width in LENGTHS:
            path = holdout / f"challenge-{width}.json"
            spec = fixture["fixture"][str(width)]
            assert spec["sha256"] == digest(path)
            expected = [(r["id"], o) for r in spec["questions"] for o in (0, 1)]
            rows = read(path)
            assert set(rows) == set(MODES)
            assert all([(r["id"], r["expected"]) for r in prompts] == expected for prompts in rows.values())
            modes = {}
            for arm in ("flash", "protected"):
                attention.mode = arm
                modes[arm] = {edit: retrieval_score(model, stack, projection, {"retrieval": rows[edit]}, context=width)
                              for edit in MODES}
            results[str(width)] = modes
    write_json(work / f"mu-lexical-eval-{name}.json", ident | {"protocol": PROTOCOL, "fixture_sha256": digest(manifest),
                                                             "outcomes": results})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("root", "source", "work"):
        parser.add_argument(arg, type=Path)
    parser.add_argument("index", type=int, choices=range(len(RUNS)))
    a = parser.parse_args()
    evaluate(a.root, a.source, a.work, a.index)
