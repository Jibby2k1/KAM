#!/usr/bin/env python3
"""Audit and freeze token-permutation training positions for direct routing."""
import argparse
from collections import Counter
from pathlib import Path
import re

from audit_kam_evidence_loss_bridge_blocks import BLOCK, TAG
from audit_kam_natural_data import stable
from kam_adapter_preservation import SEEDS, digest
from kam_math_kl_protocol import write_json
from prepare_kam_evidence_loss import PROTOCOL as ENDPOINT_PROTOCOL, read
from prepare_kam_long_hotpot_transfer import candidate, dataset, documents
from prepare_kam_long_sparse import display, load_locked_tokenizer, retrieval_segments

PROTOCOL = "kam-direct-route-position-training-v1"
SHIFTS = (0, 128, 256, 384, 640, 768, 896)
WIDTH = 4096


def training_positions(questions, seed):
    result = {}
    for linked in (False, True):
        rows = sorted((q for q in questions if q["anchored_foil"] == linked),
                      key=lambda q: stable(f"{PROTOCOL}:{seed}:{q['id']}"))
        assert len(rows) == 64
        result.update({r["id"]: SHIFTS[i % len(SHIFTS)] for i,r in enumerate(rows)})
    return result


def reorder(tokens, span, shift):
    begin, end = span
    return tokens[:begin] + tokens[end:end+shift] + tokens[begin:end] + tokens[end+shift:]


def training_span(tokenizer, row, prompts, *, width=WIDTH, max_shift=max(SHIFTS)):
    def encode(text, limit=None):
        options = {} if limit is None else {"truncation": True, "max_length": limit}
        return tokenizer.encode(text, add_special_tokens=False, **options)

    earlier, gold, foil = [tokenizer.decode(encode(display(row[k]), 256)) for k in ("earlier", "gold", "foil")]
    left, right = retrieval_segments(tokenizer, row, earlier, (gold, foil))
    _, mirrored = retrieval_segments(tokenizer, row, earlier, (foil, gold))
    tagged = tokenizer(left, add_special_tokens=False, return_offsets_mapping=True)
    offsets = tagged["offset_mapping"]
    begin_char = left.index(TAG)
    body_char = begin_char + len(TAG)
    past_char = body_char + len(earlier)
    movables = [i for i,(a,b) in enumerate(offsets) if a < b and begin_char <= a < past_char]
    begin, end = movables[0], movables[-1] + 1
    assert tokenizer.decode(tagged["input_ids"][begin:end]).lstrip().startswith("Earlier passage:")
    anchor = re.compile(r"(?<!\w)" + re.escape(row["anchor"]) + r"(?!\w)", re.IGNORECASE)
    mentions = [[i for i,(a,b) in enumerate(offsets) if a < b and a < body_char+m.end() and b > body_char+m.start()]
                for m in anchor.finditer(earlier)]
    assert mentions and all(s and begin <= s[0] <= s[-1] < end for s in mentions)
    tails = (encode(right), encode(mirrored))
    for prompt, tail in zip(prompts, tails, strict=True):
        tokens = prompt["ids"]
        assert len(tokens) == width and tokens[:len(tagged["input_ids"])] == tagged["input_ids"]
        assert tokens[-len(tail):] == tail and len(tagged["input_ids"]) + max_shift < width - len(tail)
        assert tokens[:end+max_shift] == prompts[0]["ids"][:end+max_shift]
    return {"span": [begin,end], "mentions": mentions}


def prepare(root, source, work):
    tokenizer, tokenizer_path = load_locked_tokenizer(root)
    fit, inputs, bridge = (work / n for n in ("evidence-manifest.json", "evidence-inputs.json", "bridge-block-audit.json"))
    manifest, prompts, before = map(read,(fit,inputs,bridge))
    assert manifest["protocol"] == ENDPOINT_PROTOCOL and manifest["input_sha256"] == digest(inputs)
    assert manifest["source_sha256"] == digest(source) and manifest["tokenizer_sha256"] == digest(tokenizer_path)
    assert before["training_manifest_sha256"] == digest(fit)
    questions = {q["id"]:q for q in manifest["questions"]}
    pairs = {a["id"]: (a,b) for a,b in zip(prompts[::2],prompts[1::2],strict=True) if a["id"]==b["id"]}
    assert len(questions)==len(pairs)==128 and set(pairs)==set(questions)
    rows = {}
    for raw in dataset(source):
        q = raw["_id"]
        if q not in pairs:
            continue
        cand = candidate(raw, documents(raw), "train")
        assert cand is not None and cand["anchored_foil"] == questions[q]["anchored_foil"]
        info = training_span(tokenizer,cand,pairs[q])
        original = sorted({i//BLOCK for span in info["mentions"] for i in span})
        assert original == before["questions"][q]["blocks"]
        for shift in SHIFTS:
            positive = {(i+shift)//BLOCK for span in info["mentions"] for i in span} - {0}
            assert positive and max(positive) < WIDTH//BLOCK - 2
            for p in pairs[q]:
                baseline = p["ids"]
                edited = reorder(baseline,info["span"],shift)
                begin, end = info["span"]
                assert len(edited)==WIDTH and Counter(edited)==Counter(baseline)
                assert edited[:begin]==baseline[:begin] and edited[end+shift:]==baseline[end+shift:]
        rows[q] = info
    assert set(rows) == set(questions)
    plans = {str(seed): training_positions(manifest["questions"], seed) for seed in SEEDS}
    write_json(work / "route-position-training.json", {"protocol":PROTOCOL,"source_manifest_sha256":digest(fit),
        "source_inputs_sha256":digest(inputs),"source_bridge_labels_sha256":digest(bridge),"positions":rows,
        "allowed_shifts":SHIFTS,"placement_by_seed":plans})


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for key in ("root", "source", "work"):
        cli.add_argument(key, type=Path)
    a = cli.parse_args()
    prepare(a.root,a.source,a.work)
