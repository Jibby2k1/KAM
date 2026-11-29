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
from prepare_kam_musique_oracle_answerability import LAYOUTS, PROTOCOL as ORACLE_PROTOCOL


@torch.inference_mode()
def evaluate(root, source, work, index, *, oracle_deletion=False):
    assert torch.cuda.get_device_name() == GPU
    name, identity, model, stack, projection, attention = load_checkpoint(root, source, work, index)
    stem = "musique-oracle-answerability" if oracle_deletion else "musique-native-answerability"
    protocol = ORACLE_PROTOCOL if oracle_deletion else PROTOCOL
    layouts = LAYOUTS if oracle_deletion else {str(width): width for width in WIDTHS}
    folder = work / stem
    manifest = folder / "manifest.json"
    fixture = read(manifest)
    assert fixture["protocol"] == protocol and fixture["evidence_training_sha256"] == digest(work / "evidence-manifest.json")
    if oracle_deletion:
        assert fixture["parent_sha256"] == digest(work / "musique-native-answerability" / "manifest.json")
    expected = [(q["id"]+"@"+status, q["family"], o) for q in fixture["cases"] for status in CLASSES for o in (0,1)]
    output = {}
    with attention.installed():
        for layout, width in layouts.items():
            path = folder / f"answerability-{layout}.json"
            assert fixture["input_sha256"][layout] == digest(path)
            prompts = read(path)
            assert [(r["id"], r["family"], r["expected"]) for r in prompts] == expected
            output[layout] = {}
            for mode in ("flash", "protected"):
                attention.mode = mode
                output[layout][mode] = retrieval_score(model, stack, projection, {"retrieval": prompts}, context=width)
    write_json(work / f"{stem}-{name}.json", identity | {
        "protocol": protocol, "fixture_sha256": digest(manifest), "outcomes": output})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "source", "work"):
        parser.add_argument(name, type=Path)
    parser.add_argument("index", type=int, choices=range(len(RUNS)))
    parser.add_argument("--oracle-deletion", action="store_true")
    a = parser.parse_args()
    evaluate(a.root, a.source, a.work, a.index, oracle_deletion=a.oracle_deletion)
