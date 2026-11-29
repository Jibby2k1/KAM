#!/usr/bin/env python3
"""Build verified token-permutation pairs for a direct-route positional stress test."""
import argparse
from collections import Counter
from pathlib import Path
import re

from kam_adapter_preservation import digest
from kam_math_kl_protocol import write_json
from prepare_kam_evidence_loss import read
from prepare_kam_long_sparse import display, load_locked_tokenizer, retrieval_segments

PROTOCOL = "kam-direct-route-position-v1"
WIDTHS = (4096, 8192)
BLOCK = 64
SHIFT = 8 * BLOCK
BASE_TAG = "\n\nEarlier passage:\n"
BRIDGE_TAG = "\n\nEarlier evidence passage for answering the question:\n"
BACKGROUND_TAG = "\n\nOther candidate passages from the reference collection:\n"
PLACEMENTS = ("early", "shifted")


def pairs(tokenizer, prompts, raw, width):
    def enc(txt, maximum=None):
        opts = {"truncation": True, "max_length": maximum} if maximum else {}
        return tokenizer.encode(txt, add_special_tokens=False, **opts)

    earlier, gold, foil = [tokenizer.decode(enc(display(raw[k]), 256)) for k in ("earlier", "gold", "foil")]
    bridge = tokenizer(BRIDGE_TAG + earlier, add_special_tokens=False, return_offsets_mapping=True)
    header = enc(BACKGROUND_TAG)
    move = SHIFT - len(header)
    assert move >= 1
    marker = re.compile(r"(?<!\w)" + re.escape(raw["anchor"]) + r"(?!\w)", re.IGNORECASE)
    spans = [[i for i,(a,b) in enumerate(bridge["offset_mapping"]) if a < b and
              a < len(BRIDGE_TAG)+m.end() and b > len(BRIDGE_TAG)+m.start()] for m in marker.finditer(earlier)]
    assert spans and all(spans)
    result = [[], []]
    target = None
    for item in prompts:
        ends = (gold, foil) if item["expected"] == 0 else (foil, gold)
        left, right = retrieval_segments(tokenizer, raw, earlier, ends)
        initial, tail = enc(left), enc(right)
        prefix = enc(left.split(BASE_TAG, 1)[0])
        assert len(item["ids"]) == width
        assert item["ids"][:len(initial)] == initial and item["ids"][-len(tail):] == tail
        passage = bridge["input_ids"]
        filler_width = width-len(prefix)-len(passage)-len(header)-len(tail)
        bank = item["ids"][len(initial):-len(tail)]
        assert width//2 <= filler_width <= len(bank) and filler_width > move
        filler = bank[:filler_width]
        early = prefix + passage + header + filler + tail
        shifted = prefix + header + filler[:move] + passage + filler[move:] + tail
        assert len(early) == len(shifted) == width and Counter(early) == Counter(shifted)
        assert early[:len(prefix)] == shifted[:len(prefix)] == prefix and early[-len(tail):] == shifted[-len(tail):] == tail
        blocks = {name: sorted({b for s in spans for i in s if (b := (begin+i)//BLOCK) > 0})
                  for name,begin in (("early",len(prefix)),("shifted", len(prefix)+SHIFT))}
        assert blocks["early"] and blocks["shifted"]
        assert all(i+SHIFT//BLOCK in blocks["shifted"] for i in blocks["early"])
        assert target is None or target == blocks
        target = blocks
        for container, ids in zip(result, (early,shifted), strict=True):
            container.append(item | {"ids": ids})
    return dict(zip(PLACEMENTS, result, strict=True)), target


def prepare(root, work):
    route = work / "direct-route-holdout"
    spec_path = route / "twowiki-manifest.json"
    fit = work / "bridge-block-audit.json"
    train = read(fit)
    spec = read(spec_path)
    assert train["training_manifest_sha256"] == spec["training_manifest_sha256"]
    choices = Counter(b for row in train["questions"].values() for b in row["blocks"] if b > 0)
    pin = min(choices, key=lambda b: (-choices[b],b))
    tokenizer, path = load_locked_tokenizer(root)
    assert digest(path) == spec["tokenizer_sha256"]
    record = {r["id"]:r for r in read(route / "twowiki-raw.json")["cases"]}
    manifest = {}
    out = work / "direct-route-position"
    out.mkdir(exist_ok=True)
    previous = None
    for width in WIDTHS:
        inputs = route / f"twowiki-{width}.json"
        fixed = spec["fixture"][str(width)]
        assert fixed["sha256"] == digest(inputs)
        rows = read(inputs)
        data = {m: [] for m in PLACEMENTS}
        targets = []
        for i, q in enumerate(fixed["questions"]):
            a, b = rows[2*i:2*i+2]
            assert a["id"] == b["id"] == q["id"] and (a["expected"],b["expected"]) == (0,1)
            partial, target = pairs(tokenizer, (a,b), record[q["id"]],width)
            targets.append({k:q[k] for k in ("id","family","anchored_foil")} | {"bridge_blocks":target})
            for key, prompts in partial.items():
                data[key].extend(prompts)
        assert len(targets) == 128 and (previous is None or targets == previous)
        previous = targets
        path = out / f"position-{width}.json"
        write_json(path,data)
        manifest[str(width)] = {"sha256":digest(path),"questions":targets}
    write_json(out / "manifest.json",{"protocol":PROTOCOL,"source_sha256":digest(spec_path),
        "training_annotation_sha256":digest(fit),"tokenizer_sha256":spec["tokenizer_sha256"],
        "static_block_pin":pin,"train_pin_hits":choices[pin],"train_questions":len(train["questions"]),
        "shift_tokens":SHIFT,"fixture":manifest})


if __name__ == "__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    p.add_argument("work",type=Path)
    a=p.parse_args()
    prepare(a.root,a.work)
