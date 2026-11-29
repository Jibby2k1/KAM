#!/usr/bin/env python3
"""Measure a fixed Flash window at the response boundary on native 8K inputs."""
import argparse
from hashlib import sha256
from pathlib import Path
from time import perf_counter

import torch

from eval_kam_candidate_free_deletion import BATCH, evaluate, project
from kam_adapter_preservation import digest
from kam_answer_abstention_fit import RUNS, load_trained
from kam_live_token_factorial import GPU
from kam_math_kl_protocol import write_json
from kam_native_attention_protocols import TAIL_LAYOUTS as LAYOUTS, TAIL_POLICY as TAIL
from kam_native_attention_protocols import TAIL_PROTOCOL as PROTOCOL, TAIL_READERS as MODES
from kam_native_attention_protocols import TAIL_TIMING_QUESTIONS as TIMING_QUESTIONS, TAIL_TIMING_REPEATS as TIMING_REPEATS
from kam_native_attention_protocols import WIDE_TAIL_POLICY, WIDE_TAIL_PROTOCOL, WIDE_TAIL_READERS
from prepare_kam_candidate_free_deletion import DECODE_CAP
from prepare_kam_evidence_loss import read
from prepare_kam_long_sparse import load_locked_tokenizer
from prepare_kam_musique_answerability import CLASSES
from prepare_kam_native_generation import CHUNKS, WIDTH

OBJECTIVE = "answer_and_abstention"


def open_fixture(work, layout, lock):
    label, variant = LAYOUTS[layout]
    directory = work / label
    path = directory / "tokens-{}.json".format(variant)
    manifest = directory / "manifest.json"
    spec = read(manifest)
    assert (spec["width"], spec["decode_cap"], spec["tokenizer_sha256"]) == (WIDTH, DECODE_CAP, digest(lock))
    assert tuple(map(tuple, spec["chunks"])) == CHUNKS and len(spec["cases"]) == 116
    pin = spec["input_sha256"]
    assert digest(path) == (pin if isinstance(pin, str) else pin[variant])
    cases = read(path)
    assert [(r["id"], r["status"]) for r in cases] == [(r["id"], s) for r in spec["cases"] for s in CLASSES]
    if layout == "padded":
        assert spec["exact_extension_checks"] == 232 and spec["added_reference_tokens"] == 7168
    return manifest, cases


def time_first_token(model, stack, attention, samples, modes):
    ids = sorted({r["id"] for r in samples}, key=lambda k: sha256((PROTOCOL + k).encode()).digest())[:TIMING_QUESTIONS]
    lookup = {(r["id"], r["status"]): r["ids"] for r in samples}
    records = [lookup[i, s] for i in ids for s in CLASSES]
    assert len(records) == 2 * BATCH
    end = WIDTH - DECODE_CAP
    assert WIDTH - 32 <= end - 1 < WIDTH
    mask = torch.ones((BATCH, WIDTH), device="cuda", dtype=torch.bool)
    positions = torch.arange(WIDTH, device="cuda").expand(BATCH, -1).contiguous()
    stack.context(mask, False)
    measurements = []

    def invoke(mode, tokens):
        attention.mode = mode
        return project(model, tokens, mask, positions, end - 1)

    for at in range(0, len(records), BATCH):
        tokens = torch.zeros((BATCH, WIDTH), device="cuda", dtype=torch.long)
        tokens[:, :end] = torch.tensor(records[at:at + BATCH], device="cuda")
        for mode in modes:
            logits = invoke(mode, tokens)
            assert logits.shape == (BATCH, 128256) and torch.isfinite(logits).all()
            del logits
        paired = []
        for repeat in range(TIMING_REPEATS):
            cell = {}
            shift = (repeat + at // BATCH) % len(modes)
            for mode in modes[shift:] + modes[:shift]:
                torch.cuda.synchronize()
                before = torch.cuda.memory_allocated()
                torch.cuda.reset_peak_memory_stats()
                start = perf_counter()
                logits = invoke(mode, tokens)
                torch.cuda.synchronize()
                elapsed = perf_counter() - start
                peak = torch.cuda.max_memory_allocated() - before
                assert logits.numel() == 513024 and elapsed > 0 and peak > 0
                del logits
                cell[mode] = {"seconds": elapsed, "incremental_peak_bytes": peak}
            paired.append(cell)
        measurements.append(paired)
    return {"case_ids": ids, "paired_measurements": measurements}


@torch.inference_mode()
def run(root, source, work, index, mode, layout, shard, wide=False):
    assert torch.cuda.get_device_name() == GPU and RUNS[index][1] == OBJECTIVE
    name, model, stack, attention, checkpoint = load_trained(root, source, work, index)
    tokenizer, lock = load_locked_tokenizer(root)
    window, protocol, modes, output = ((256, WIDE_TAIL_PROTOCOL, WIDE_TAIL_READERS, "response-wide-tail")
                                       if wide else (32, PROTOCOL, MODES, "response-tail"))
    metadata = checkpoint | {"protocol": protocol, "fit_protocol": checkpoint["protocol"],
        "width": WIDTH, "decode_cap": DECODE_CAP, "batch": BATCH, "tail_queries": window}
    with attention.installed():
        if mode == "quality":
            assert layout is not None and shard is not None
            fixture, rows = open_fixture(work, layout, lock)
            start, stop = CHUNKS[shard]
            outcome = evaluate(model, stack, attention, tokenizer, rows[start:stop], WIDE_TAIL_POLICY if wide else TAIL, WIDTH)
            metadata |= {"layout": layout, "shard": shard, "test_fixture_sha256": digest(fixture), "outcomes": outcome}
            path = work / f"{output}-quality-{name}-{layout}-{shard}.json"
        else:
            assert mode == "timing" and layout is None and shard is None
            timing = {}
            for label in LAYOUTS:
                fixture, rows = open_fixture(work, label, lock)
                timing[label] = {"fixture_sha256": digest(fixture), **time_first_token(model, stack, attention, rows, modes)}
            metadata |= {"timing_cap": TIMING_REPEATS, "timing": timing}
            path = work / f"{output}-timing-{name}.json"
    write_json(path, metadata)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "source", "work"):
        parser.add_argument(name, type=Path)
    parser.add_argument("index", type=int, choices=[i for i, r in enumerate(RUNS) if r[1] == OBJECTIVE])
    parser.add_argument("mode", choices=("quality", "timing"))
    parser.add_argument("--layout", choices=LAYOUTS)
    parser.add_argument("--shard", type=int, choices=range(len(CHUNKS)))
    parser.add_argument("--wide", action="store_true")
    args = parser.parse_args()
    run(args.root, args.source, args.work, args.index, args.mode, args.layout, args.shard, args.wide)
