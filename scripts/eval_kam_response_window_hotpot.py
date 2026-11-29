#!/usr/bin/env python3
"""Evaluate selective response tails on the separate frozen 8K HotpotQA pairs."""
import argparse
from pathlib import Path

import torch

from eval_kam_long_sparse import retrieval_score
from kam_adapter_preservation import digest
from kam_answer_abstention_fit import RUNS, load_trained
from kam_live_token_factorial import GPU
from kam_math_kl_protocol import write_json
from kam_native_attention_protocols import WIDE_TAIL_READERS
from prepare_kam_evidence_loss import read
from prepare_kam_long_sparse import load_locked_tokenizer

PROTOCOL = "kam-response-window-hotpot-transfer-v1"
OFFSET_DEV = "kam-response-window-hotpot-offset-dev-v1"
OBJECTIVE = "answer_and_abstention"
WIDTH = 8192


@torch.inference_mode()
def run(root, source, work, index, mode, offset_dev=False):
    assert torch.cuda.get_device_name() == GPU and RUNS[index][1] == OBJECTIVE
    name, model, stack, attention, checkpoint = load_trained(root, source, work, index)
    holdout = work / "replication-manifest.json"
    holdout_spec = read(holdout)
    fit_manifest = work / "answer-abstention-fit" / "manifest.json"
    training = read(work / "evidence-manifest.json")
    assert digest(holdout) == training["eval_manifest_sha256"][-1]
    assert digest(fit_manifest) == checkpoint["fit_fixture_sha256"]
    assert (holdout_spec["protocol"], holdout_spec["width"]) == ("kam-hotpot-8k-replication-v1", WIDTH)
    if offset_dev:
        manifest = work / "hotpot-manifest.json"
        sample = work / "hotpot-8192.json"
        spec = read(manifest)
        assert digest(manifest) == training["eval_manifest_sha256"][1]
        panel = spec["fixture"][str(WIDTH)]
        cases, pin, count, protocol = panel["questions"], panel["sha256"], 128, OFFSET_DEV
        untouched = holdout_spec["questions"]
        for field in ("id", "family"):
            assert {r[field] for r in cases}.isdisjoint(r[field] for r in untouched)
        assert {i for r in cases for i in r["support_ids"]}.isdisjoint(i for r in untouched for i in r["support_ids"])
        output = "response-window-offset-dev"
    else:
        manifest, sample, spec = holdout, work / "replication-inputs.json", holdout_spec
        cases, pin, count, protocol = spec["questions"], spec["input_sha256"], 256, PROTOCOL
        output = "response-window-hotpot"
    assert len(cases) == count and digest(sample) == pin
    ids = {r["id"] for r in cases}
    assert len(ids) == len(cases) and ids.isdisjoint(r["id"] for r in training["questions"])
    assert ids.isdisjoint(r["id"] for r in read(fit_manifest)["cases"])
    tokens = read(sample)
    expected = [(r["id"], r["family"], answer) for r in cases for answer in (0, 1)]
    assert [(r["id"], r["family"], r["expected"]) for r in tokens] == expected
    tokenizer, lock = load_locked_tokenizer(root)
    assert digest(lock) == spec["tokenizer_sha256"]
    labels = [tokenizer.encode(char, add_special_tokens=False) for char in ("A", "B")]
    assert all(len(token) == 1 for token in labels) and labels[0] != labels[1] and model.lm_head.bias is None
    projection = model.lm_head.weight.index_select(0, torch.tensor([v[0] for v in labels], device="cuda"))
    attention.mode = mode
    with attention.installed():
        result = retrieval_score(model, stack, projection, {"retrieval": tokens}, context=WIDTH)
    write_json(work / f"{output}-{name}-{mode}.json", checkpoint | {"protocol": protocol,
        "fit_protocol": checkpoint["protocol"], "reader": mode, "width": WIDTH,
        "fixture_sha256": digest(manifest), "outcomes": result})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "source", "work"):
        parser.add_argument(name, type=Path)
    parser.add_argument("index", type=int, choices=[i for i, r in enumerate(RUNS) if r[1] == OBJECTIVE])
    parser.add_argument("mode", choices=WIDE_TAIL_READERS)
    parser.add_argument("--offset-dev", action="store_true")
    args = parser.parse_args()
    run(args.root, args.source, args.work, args.index, args.mode, args.offset_dev)
