#!/usr/bin/env python3
"""Swap a natural bridge and an equal-length background span across two older sites."""
import argparse
from collections import Counter
from pathlib import Path

from audit_kam_natural_data import stable
from kam_adapter_preservation import digest
from kam_math_kl_protocol import write_json
from prepare_kam_evidence_loss import read
from prepare_kam_long_sparse import load_locked_tokenizer
from prepare_kam_musique_route_transfer import BLOCK, WIDTH


PROTOCOL = "kam-native-route-content-crossover-v1"
PLACEMENTS = ("gold-first", "gold-second")
INTERVALS = ((20, 40), (58, 78))


def shifts(qid):
    return [int(stable(f"{PROTOCOL}:{i}:{qid}")[:12], 16) % (high - low + 1) + low
            for i, (low, high) in enumerate(INTERVALS)]


def header_length(tokenizer, tokens):
    lengths = [i for i in range(1, min(len(tokens), 20))
               if tokenizer.decode(tokens[:i]).strip() == "Earlier passage:"]
    assert lengths and len(tokens) > max(lengths)
    return max(lengths)


def crossover(tokenizer, rows, case):
    begin, end = case["token_span"]
    width = end-begin
    steps = shifts(case["id"])
    sites = [begin + BLOCK*step for step in steps]
    assert end <= sites[0] and sites[0]+width <= sites[1] and sites[1]+width < WIDTH-4*BLOCK
    prefix = rows[0]["ids"][:sites[1]+width]
    assert rows[1]["ids"][:len(prefix)] == prefix
    gold = prefix[begin:end]
    header = header_length(tokenizer, gold)
    foil = gold[:header] + prefix[sites[1]+header:sites[1]+width]
    neutral = prefix[sites[0]:sites[0]+width]
    assert len(foil) == len(gold) == len(neutral) == width and foil != gold
    assert gold[:header] == foil[:header]
    answers = {p: [] for p in PLACEMENTS}
    for case_row in rows:
        ids = case_row["ids"]
        candidates = []
        for p, sections in zip(PLACEMENTS, ((gold, foil), (foil, gold)), strict=True):
            base = ids.copy()
            base[begin:end] = neutral
            for at, text in zip(sites, sections, strict=True):
                base[at:at + width] = text
            assert len(base) == WIDTH
            assert base[:begin] == ids[:begin] and base[sites[1]+width:] == ids[sites[1]+width:]
            answers[p].append(case_row | {"ids": base})
            candidates.append(base)
        a, b = candidates
        assert Counter(a) == Counter(b)
        assert a[:sites[0]] == b[:sites[0]] and a[sites[0]+width:sites[1]] == b[sites[0]+width:sites[1]]
        assert a[sites[1]+width:] == b[sites[1]+width:]
        assert a[sites[0]:sites[0]+width] == b[sites[1]:sites[1]+width] == gold
        assert a[sites[1]:sites[1]+width] == b[sites[0]:sites[0]+width] == foil
    targets = [[b + shift for b in case["bridge_blocks"]["early"]] for shift in steps]
    assert set(targets[0]).isdisjoint(targets[1]) and all(0 < b < WIDTH//BLOCK-2 for group in targets for b in group)
    return answers, {k: case[k] for k in ("id", "family", "linked")} | {
        "sites": sites, "passage_tokens": width, "same_header_tokens": header, "block_targets": targets}


def prepare(root, work):
    source = work / "musique-route-transfer"
    meta, inputs = source / "manifest.json", source / "inputs.json"
    manifest, prompts = map(read, (meta, inputs))
    assert digest(inputs) == manifest["inputs_sha256"] and manifest["width"] == WIDTH
    tokenizer, tok_path = load_locked_tokenizer(root)
    active = manifest["questions"]
    early = prompts["early"]
    assert len(active) == 64 and len(early) == 2*len(active)
    panels, cases = {p: [] for p in PLACEMENTS}, []
    for i, case in enumerate(active):
        rows = early[2*i:2*i+2]
        assert [(r["id"],r["family"],r["expected"]) for r in rows] == [(case["id"],case["family"],o) for o in (0,1)]
        payload, metadata = crossover(tokenizer, rows, case)
        for p in panels:
            panels[p].extend(payload[p])
        cases.append(metadata)
    destination = work / "mu-route-content-crossover"
    destination.mkdir(exist_ok=True)
    path = destination / "inputs.json"
    write_json(path, panels)
    write_json(destination / "manifest.json", {"protocol": PROTOCOL, "width": WIDTH, "source_sha256": digest(meta),
        "tokenizer_sha256": digest(tok_path), "inputs_sha256": digest(path), "position_block_intervals": INTERVALS,
        "questions": cases})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "work"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    prepare(args.root, args.work)
