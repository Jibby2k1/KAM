#!/usr/bin/env python3
"""Audit link-bearing training blocks before considering direct routing supervision."""
import argparse
from collections import Counter
from pathlib import Path
import re

from kam_adapter_preservation import digest
from kam_math_kl_protocol import write_json
from prepare_kam_evidence_loss import PROTOCOL as TRAIN_PROTOCOL, read
from prepare_kam_long_hotpot_transfer import candidate, dataset, documents
from prepare_kam_long_sparse import display, load_locked_tokenizer, retrieval_segments

PROTOCOL = "kam-evidence-loss-bridge-blocks-v1"
BLOCK = 64
TAG = "\n\nEarlier passage:\n"


def bridge_cover(tokenizer, row, prompts):
    segments = [tokenizer.decode(tokenizer.encode(display(row[k]), add_special_tokens=False, truncation=True,
                                                   max_length=256)) for k in ("earlier", "gold", "foil")]
    earlier, gold, foil = segments
    prefix, _ = retrieval_segments(tokenizer, row, earlier, (gold, foil))
    offset = prefix.index(TAG) + len(TAG)
    assert prefix[offset:offset + len(earlier)] == earlier
    enc = tokenizer(prefix, add_special_tokens=False, return_offsets_mapping=True)
    assert all(p["ids"][:len(enc["input_ids"])] == enc["input_ids"] for p in prompts)
    covers = []
    key = r"(?<!\w)" + re.escape(row["anchor"]) + r"(?!\w)"
    for match in re.finditer(key, earlier, re.IGNORECASE):
        left, right = offset + match.start(), offset + match.end()
        hits = [i for i, (start, stop) in enumerate(enc["offset_mapping"])
                if start < stop and start < right and stop > left]
        assert hits
        covers.append(sorted({i // BLOCK for i in hits}))
    assert covers, row["id"]
    return {"linked": row["anchored_foil"], "blocks": sorted({b for span in covers for b in span}),
            "mention_cover": covers, "whole_mention_outside_first": any(0 not in cover for cover in covers)}


def audit(root, path, work):
    tokenizer, tokenizer_path = load_locked_tokenizer(root)
    manifest, inputs = (work / name for name in ("evidence-manifest.json", "evidence-inputs.json"))
    fit = read(manifest)
    assert fit["protocol"] == TRAIN_PROTOCOL and fit["source_sha256"] == digest(path)
    assert fit["tokenizer_sha256"] == digest(tokenizer_path) and fit["input_sha256"] == digest(inputs)
    chosen = {r["id"]: r for r in fit["questions"]}
    pairs = {}
    for p in read(inputs):
        pairs.setdefault(p["id"], []).append(p)
    observations = {}
    for raw in dataset(path):
        ident = raw["_id"]
        if ident not in chosen:
            continue
        row = candidate(raw, documents(raw), "train")
        assert row is not None and row["anchored_foil"] == chosen[ident]["anchored_foil"]
        observations[ident] = bridge_cover(tokenizer, row, pairs[ident])
    assert set(observations) == set(chosen)
    counts = {}
    for name, flag in (("all", None), ("linked", True), ("unlinked", False)):
        items = [r for r in observations.values() if flag is None or r["linked"] == flag]
        counts[name] = {"questions": len(items), "first_only": sum(r["blocks"] == [0] for r in items),
            "whole_mention_outside_first": sum(r["whole_mention_outside_first"] for r in items),
            "distinct_anchor_block_counts": dict(Counter(len(r["blocks"]) for r in items))}
    write_json(work / "bridge-block-audit.json", {"protocol": PROTOCOL, "training_manifest_sha256": digest(manifest),
        "block_width": BLOCK, "counts": counts, "questions": observations})


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for arg in ("root", "source", "work"):
        p.add_argument(arg, type=Path)
    a = p.parse_args()
    audit(a.root, a.source, a.work)
