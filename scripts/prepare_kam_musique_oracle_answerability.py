#!/usr/bin/env python3
"""Freeze a matched deletion and position diagnostic on labeled MuSiQue passages."""
import argparse
from collections import Counter
from pathlib import Path
import re

from audit_kam_natural_data import stable
from kam_adapter_preservation import digest
from kam_math_kl_protocol import write_json
from prepare_kam_evidence_loss import read
from prepare_kam_long_sparse import display, literal, load_locked_tokenizer
from prepare_kam_musique_answerability import CLASSES, DEPTHS, MINIMUM, PASSAGE_TOKENS


PROTOCOL = "kam-musique-single-support-deletion-v1"
LAYOUTS = {"compact": 1024, "early": 8192, "late": 8192}
LABELS = ("The passages contain enough evidence.", "At least one required piece of evidence is missing.")


def word_set(text):
    return set(re.findall(r"\w{3,}", text.casefold()))


def make_case(tokenizer, row, parent, pool, *, layouts=LAYOUTS):
    def encode(text):
        return tokenizer.encode(text, add_special_tokens=False)

    def passage(doc):
        return encode(display(doc))[:PASSAGE_TOKENS]

    supports = set(row["support_ids"])
    removed = row["support_ids"][row["removed_step"]]
    present = {d["id"]: d for d in row["present"]}
    originals = {doc_id: passage(present[doc_id]) for doc_id in supports}
    removed_tokens = originals[removed]
    witnesses = row["support_checks"][row["removed_step"]]["literals"]
    assert any(literal(term, tokenizer.decode(removed_tokens)) for term in witnesses)
    query = word_set(row["question"])
    # Choose among native distractors using only surface overlap and frozen IDs.
    replacements = {}
    for doc in (*row["present"], *row["missing"]):
        key = doc["id"]
        if key in supports or key in replacements:
            continue
        tokens = passage(doc)
        if len(tokens) < len(removed_tokens):
            continue
        truncated = tokens[:len(removed_tokens)]
        visible = tokenizer.decode(truncated)
        if any(literal(term, visible) for term in witnesses):
            continue
        replacements[key] = (-len(query & word_set(visible)), stable(PROTOCOL + key), truncated)
    if not replacements:
        return None
    replacement = min(replacements, key=replacements.get)

    ending = encode("\n\n")
    sections = {}
    replaced_start = None
    for status in CLASSES:
        evidence = encode("Candidate passages:\n\n")
        for doc in row["present"]:
            key = doc["id"]
            if key not in supports:
                continue
            if key == removed:
                if replaced_start is not None:
                    assert replaced_start == len(evidence)
                replaced_start = len(evidence)
            tokens = replacements[replacement][2] if status == "missing" and key == removed else originals[key]
            evidence += tokens + ending
        sections[status] = evidence
    assert replaced_start is not None
    stop = replaced_start + len(removed_tokens)
    a, b = (sections[status] for status in CLASSES)
    assert len(a) == len(b) and a[:replaced_start] == b[:replaced_start] and a[stop:] == b[stop:]
    filler_head = encode("Additional reference passages:\n\n")
    filler_tokens = []
    for k in parent["supplemental_ids"]:
        filler_tokens.extend(encode(display(pool[k]) + "\n\n")[:192])
        if len(filler_tokens) >= max(layouts.values()):
            break

    marker = "__MATCHED_PASSAGES__"
    prompts = {layout: [] for layout in layouts}
    offsets = {layout: {} for layout in layouts}
    for status in CLASSES:
        labels = LABELS if status == "present" else LABELS[::-1]
        for expected, order in enumerate((labels, labels[::-1])):
            text = ("Use only the passages below. Decide whether they jointly contain enough evidence to answer the question. "
                    "Reply with A or B.\n\nQuestion: " + row["question"] + "\n\n" + marker +
                    "\n\nA. " + order[0] + "\nB. " + order[1] + "\n\nChoice:")
            rendered = tokenizer.apply_chat_template([{"role": "user", "content": text}], tokenize=False,
                                                     add_generation_prompt=True)
            prefix, suffix = map(encode, rendered.split(marker))
            evidence = sections[status]
            for layout, width in layouts.items():
                size = width - len(prefix) - len(suffix) - len(filler_head) - len(evidence)
                assert 0 < size <= len(filler_tokens)
                filler = filler_head + filler_tokens[:size]
                body = (evidence, filler) if layout.endswith("early") else (filler, evidence)
                tokens = prefix + body[0] + body[1] + suffix
                assert len(tokens) == width
                offset = len(prefix) + replaced_start + (0 if layout.endswith("early") else len(filler))
                order_id = expected if status == "present" else 1 - expected
                assert offsets[layout].setdefault(order_id, offset) == offset
                prompts[layout].append({"id": row["id"] + "@" + status, "family": row["family"],
                                        "expected": expected, "ids": tokens})
    for layout, rows in prompts.items():
        for i in (0, 1):
            start = offsets[layout][i]
            end = start + len(removed_tokens)
            pos, neg = rows[i]["ids"], rows[3-i]["ids"]  # Identical choice strings.
            assert pos != neg and pos[:start] == neg[:start] and pos[end:] == neg[end:]
    for layout in layouts:
        if layout.endswith("early"):
            partner = layout.removesuffix("early") + "late"
            if partner in layouts:
                assert layouts[layout] == layouts[partner]
                for a, b in zip(prompts[layout], prompts[partner], strict=True):
                    assert Counter(a["ids"]) == Counter(b["ids"])
    return (prompts, {k: parent[k] for k in ("id", "family", "depth", "removed_step")} | {
        "removed_tokens": len(removed_tokens), "removed_offsets": offsets, "replacement_id": replacement,
        "same_witness_elsewhere": any(literal(term, tokenizer.decode(tokens))
            for key, tokens in originals.items() if key != removed for term in witnesses)})


def prepare(root, parent, output):
    tokenizer, tokenizer_path = load_locked_tokenizer(root)
    parent_manifest, raw = parent / "manifest.json", parent / "native-pairs.json"
    manifest, source = read(parent_manifest), read(raw)
    assert manifest["raw_cases_sha256"] == digest(raw)
    assert manifest["tokenizer_sha256"] == digest(tokenizer_path)
    source_by_id = {row["id"]: row for row in source["cases"]}
    original_rows = [source_by_id[row["id"]] for row in manifest["cases"]]
    all_docs = {d["id"]: d for row in original_rows for field in CLASSES for d in row[field]}
    matched = [case for row, p in zip(original_rows, manifest["cases"], strict=True)
               if (case := make_case(tokenizer, row, p, all_docs)) is not None]
    by_depth = Counter(case[1]["depth"] for case in matched)
    balanced = min(by_depth[d] for d in DEPTHS)
    output.mkdir(parents=True, exist_ok=True)
    write_json(output / "eligibility.json", {"protocol": PROTOCOL, "by_depth": by_depth,
                                           "eligible": balanced >= MINIMUM, "per_depth": balanced})
    if balanced < MINIMUM:
        return
    runs = [case for depth in DEPTHS for case in [x for x in matched if x[1]["depth"] == depth][:balanced]]
    hashes = {}
    for layout in LAYOUTS:
        path = output / f"answerability-{layout}.json"
        write_json(path, [row for outputs, _ in runs for row in outputs[layout]])
        hashes[layout] = digest(path)
    write_json(output / "manifest.json", {"protocol": PROTOCOL, "parent_sha256": digest(parent_manifest),
        "evidence_training_sha256": manifest["evidence_training_sha256"], "input_sha256": hashes,
        "layouts": LAYOUTS, "cases": [case for _, case in runs], "tokenizer_sha256": digest(tokenizer_path)})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "parent", "output"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    prepare(args.root, args.parent, args.output)
