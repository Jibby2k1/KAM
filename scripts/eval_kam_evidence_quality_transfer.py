#!/usr/bin/env python3
"""Test matched binary evidence training on the frozen native four-choice QA panel."""
import argparse
from pathlib import Path

import torch

from eval_kam_evidence_loss_extensions import RUNS as FITS, load_checkpoint
from eval_kam_quality_native import logits
from kam_adapter_preservation import digest
from kam_evidence_loss import RUNS
from kam_live_token_factorial import GPU
from kam_math_kl_protocol import write_json
from prepare_kam_evidence_loss import read
from prepare_kam_long_sparse import load_locked_tokenizer
from prepare_kam_quality_native import LABELS, PROTOCOL as NATIVE_PROTOCOL

PROTOCOL = "kam-evidence-quality-transfer-v1"


@torch.inference_mode()
def evaluate(root, source, work, panel, index):
    seed, arm, objective = RUNS[index]
    assert torch.cuda.get_device_name() == GPU
    name, ident, model, stack, _, attention = load_checkpoint(root, source, work, FITS.index((seed, objective)), arm=arm)
    path, inputs = (panel / n for n in ("quality-manifest.json", "quality-inputs.json"))
    manifest, raw = map(read, (path, inputs))
    tokenizer, tok_file = load_locked_tokenizer(root)
    assert (manifest["protocol"], manifest["inputs_sha256"], manifest["tokenizer_sha256"]) == (
        NATIVE_PROTOCOL, digest(inputs), digest(tok_file))
    assert len(raw) == len(manifest["selected"]) == 452
    choices = [tokenizer.encode(c, add_special_tokens=False) for c in LABELS]
    assert all(len(c) == 1 for c in choices) and len({c[0] for c in choices}) == 4
    projection = model.lm_head.weight.index_select(0, torch.tensor([c[0] for c in choices], device="cuda"))
    result = {}
    with attention.installed():
        for mode in ("flash", "protected", "question-only"):
            attention.mode = "flash" if mode == "question-only" else mode
            key = "question_only" if mode == "question-only" else "full"
            records = []
            for row, data in zip(manifest["selected"], raw, strict=True):
                assert row["id"] == data["id"]
                tokens = data[key]
                assert len(tokens) == 4
                if key == "full":
                    assert [len(p) for p in tokens] == row["lengths"]
                records.append({"id": row["id"], "logits": logits(model, stack, projection, tokens)})
            result[mode] = records
            print(name, mode, len(records), flush=True)
    write_json(work / f"quality-transfer-{name}.json", ident | {"protocol": PROTOCOL,
               "training_arm": arm, "quality_manifest_sha256": digest(path), "outcomes": result})


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for arg in ("root", "source", "work", "panel"):
        p.add_argument(arg, type=Path)
    p.add_argument("index", type=int, choices=range(len(RUNS)))
    a = p.parse_args()
    evaluate(a.root, a.source, a.work, a.panel, a.index)
