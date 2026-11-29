#!/usr/bin/env python3
"""Measure the predeclared bridge-order pair on frozen compact readers."""
import argparse
from pathlib import Path

import torch

from eval_kam_candidate_free_deletion import BATCH, evaluate
from kam_adapter_preservation import digest
from kam_answer_abstention_fit import RUNS, load_trained
from kam_live_token_factorial import GPU
from kam_math_kl_protocol import write_json
from prepare_kam_candidate_free_deletion import DECODE_CAP
from prepare_kam_compact_bridge_order import CHUNKS, DIRECTORY, POLICIES, PROTOCOL
from prepare_kam_compact_retrieve_read import WIDTH
from prepare_kam_evidence_loss import read
from prepare_kam_long_sparse import load_locked_tokenizer
from prepare_kam_musique_answerability import CLASSES

OBJECTIVE = "answer_and_abstention"
READERS = ("protected", "flash")


@torch.inference_mode()
def run(root, source, work, index, shard, reader):
    assert torch.cuda.get_device_name() == GPU and RUNS[index][1] == OBJECTIVE
    name, model, stack, attention, checkpoint = load_trained(root, source, work, index)
    tokenizer, lock = load_locked_tokenizer(root)
    manifest = work / DIRECTORY / "manifest.json"
    spec = read(manifest)
    assert spec["tokenizer_sha256"] == digest(lock) and spec["compact_reference_sha256"] == digest(
        work / "compact-retrieve-read" / "manifest.json")
    assert (spec["protocol"], spec["width"], spec["decode_cap"], tuple(map(tuple, spec["chunks"]))) == (
        PROTOCOL, WIDTH, DECODE_CAP, CHUNKS)
    expect = [(r["id"], status) for r in spec["cases"] for status in CLASSES]
    first, last = CHUNKS[shard]
    assert (last - first) % BATCH == 0
    outcomes = {}
    for policy in POLICIES:
        path = manifest.with_name(f"tokens-{policy}.json")
        assert spec["input_sha256"][policy] == digest(path)
        samples = read(path)
        assert [(r["id"], r["status"]) for r in samples] == expect
        with attention.installed():
            outcomes[policy] = evaluate(model, stack, attention, tokenizer, samples[first:last], reader, WIDTH)
    write_json(work / f"compact-bridge-order-eval-{name}-{shard}-{reader}.json", checkpoint | {
        "protocol": PROTOCOL, "fit_protocol": checkpoint["protocol"], "test_fixture_sha256": digest(manifest),
        "width": WIDTH, "decode_cap": DECODE_CAP, "batch": BATCH, "reader": reader, "shard": shard,
        "results": outcomes,
    })


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "source", "work"):
        parser.add_argument(name, type=Path)
    parser.add_argument("index", type=int, choices=[i for i, r in enumerate(RUNS) if r[1] == OBJECTIVE])
    parser.add_argument("shard", type=int, choices=range(len(CHUNKS)))
    parser.add_argument("reader", choices=READERS)
    args = parser.parse_args()
    run(args.root, args.source, args.work, args.index, args.shard, args.reader)
