#!/usr/bin/env python3
"""Test binary evidence adaptation on paired native answerability recognition."""
import argparse
from pathlib import Path

import torch

from eval_kam_evidence_loss_extensions import RUNS, load_checkpoint
from eval_kam_long_sparse import retrieval_score
from kam_adapter_preservation import digest
from kam_live_token_factorial import GPU
from kam_math_kl_protocol import write_json
from prepare_kam_evidence_loss import read
from prepare_kam_musique_answerability import CLASSES, PROTOCOL, WIDTHS


@torch.inference_mode()
def evaluate(root, source, work, index):
    assert torch.cuda.get_device_name() == GPU
    name, identity, model, stack, projection, attention = load_checkpoint(root, source, work, index)
    folder = work / "musique-native-answerability"
    manifest = folder / "manifest.json"
    fixture = read(manifest)
    assert fixture["protocol"] == PROTOCOL and fixture["evidence_training_sha256"] == digest(work / "evidence-manifest.json")
    expected = [(q["id"]+"@"+status, q["family"], o) for q in fixture["cases"] for status in CLASSES for o in (0,1)]
    output = {}
    with attention.installed():
        for width in WIDTHS:
            path = folder / f"answerability-{width}.json"
            assert fixture["input_sha256"][str(width)] == digest(path)
            prompts = read(path)
            assert [(r["id"], r["family"], r["expected"]) for r in prompts] == expected
            output[str(width)] = {}
            for mode in ("flash", "protected"):
                attention.mode = mode
                output[str(width)][mode] = retrieval_score(model, stack, projection, {"retrieval": prompts}, context=width)
    write_json(work / f"musique-native-answerability-{name}.json", identity | {
        "protocol": PROTOCOL, "fixture_sha256": digest(manifest), "outcomes": output})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "source", "work"):
        parser.add_argument(name, type=Path)
    parser.add_argument("index", type=int, choices=range(len(RUNS)))
    a = parser.parse_args()
    evaluate(a.root, a.source, a.work, a.index)
