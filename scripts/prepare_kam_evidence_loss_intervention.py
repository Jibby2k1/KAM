#!/usr/bin/env python3
"""Build length- and position-matched earlier-evidence and background edits."""
import argparse
from pathlib import Path

from audit_kam_natural_data import stable
from kam_adapter_preservation import digest
from kam_math_kl_protocol import write_json
from prepare_kam_evidence_loss import read
from prepare_kam_long_sparse import display, literal, load_locked_tokenizer, retrieval_segments

PROTOCOL = "kam-evidence-loss-intervention-v1"
MODES = ("earlier", "background")
LENGTHS = (4096, 8192)
PER_COHORT = 24


def replace(tokens, start, donor):
    return tokens[:start] + donor + tokens[start + len(donor):]


def editable(tokenizer, raw, examples):
    def encode(text, limit=None):
        options = {} if limit is None else {"truncation": True, "max_length": limit}
        return tokenizer.encode(text, add_special_tokens=False, **options)

    earlier, gold, foil = [tokenizer.decode(encode(display(raw[k]), 256)) for k in ("earlier", "gold", "foil")]
    prefix, right = retrieval_segments(tokenizer, raw, earlier, (gold, foil))
    other_prefix, other_right = retrieval_segments(tokenizer, raw, earlier, (foil, gold))
    assert prefix == other_prefix
    tag = "\n\nEarlier passage:\n"
    c0 = prefix.index(tag) + len(tag)
    c1 = c0 + len(earlier)
    assert prefix[c0:c1] == earlier
    tokenized = tokenizer(prefix, add_special_tokens=False, return_offsets_mapping=True)
    inside = [i for i, (a, b) in enumerate(tokenized["offset_mapping"]) if c0 <= a < b <= c1 and i >= 64]
    if not inside:
        return None
    start, stop = inside[0], inside[-1] + 1
    bg = len(tokenized["input_ids"])
    assert 64 <= start < stop <= bg
    donor_start = bg + 384 + int(stable(PROTOCOL + raw["id"])[:8], 16) % 384
    tails = [encode(right), encode(other_right)]
    donor = None
    edited = {}
    for width, pair in examples.items():
        variants = {m: [] for m in MODES}
        for prompt, tail in zip(pair, tails, strict=True):
            tokens = prompt["ids"]
            assert len(tokens) == width and tokens[:bg] == tokenized["input_ids"] and tokens[-len(tail):] == tail
            length = stop - start
            assert donor_start + length < width - len(tail)
            selected = tokens[donor_start:donor_start + length]
            if donor is None:
                donor = selected
            if selected != donor:
                return None
            edits = (replace(tokens, start, donor), replace(tokens, bg, donor))
            if literal(raw["anchor"], tokenizer.decode(edits[0][:bg])) or any(
                    literal(a, tokenizer.decode(donor)) for a in [raw["anchor"], *raw["answers"]]):
                return None
            for mode, changed in zip(MODES, edits, strict=True):
                assert changed[:64] == tokens[:64] and changed[-len(tail):] == tail and len(changed) == width
                variants[mode].append(prompt | {"ids": changed})
        edited[width] = variants
    return {"earlier": [start, stop], "background": [bg, bg + len(donor)],
            "donor": [donor_start, donor_start + len(donor)]}, edited


def prepare(root, source, raw_path, name, prefix, output):
    tokenizer, tokenizer_path = load_locked_tokenizer(root)
    manifest = source / f"{prefix}-manifest.json"
    spec = read(manifest)
    assert spec["tokenizer_sha256"] == digest(tokenizer_path)
    cases = spec["fixture"]["4096"]["questions"]
    assert [r["id"] for r in cases] == [r["id"] for r in spec["fixture"]["8192"]["questions"]]
    allowed = {r["id"]: r for r in read(raw_path)["cases"]}
    rows = {}
    for width in LENGTHS:
        packed = source / f"{prefix}-{width}.json"
        assert digest(packed) == spec["fixture"][str(width)]["sha256"]
        raw = read(packed)
        data = raw["retrieval"] if isinstance(raw, dict) else raw
        assert [(r["id"], r["expected"]) for r in data] == [(r["id"], o) for r in cases for o in (0, 1)]
        rows[width] = {r["id"]: data[2 * i:2 * i + 2] for i, r in enumerate(cases)}
    outcome = {width: {mode: [] for mode in MODES} for width in LENGTHS}
    edits = []
    for linked in (True, False):
        count = 0
        candidates = sorted((r for r in cases if r["anchored_foil"] == linked),
                            key=lambda r: stable(PROTOCOL + r["id"]))
        for row in candidates:
            ident = row["id"]
            pair = {w: r[ident] for w, r in rows.items()}
            result = editable(tokenizer, allowed[ident], pair)
            if result is None:
                continue
            edit, data = result
            edits.append({k: row[k] for k in ("id", "family", "anchored_foil")} | edit)
            for width in LENGTHS:
                for mode in MODES:
                    outcome[width][mode].extend(data[width][mode])
            count += 1
            if count == PER_COHORT:
                break
        assert count == PER_COHORT, (name, linked, count)
    out = output / f"intervention-{name}-inputs.json"
    write_json(out, outcome)
    write_json(output / f"intervention-{name}-manifest.json", {"protocol": PROTOCOL, "corpus": name,
        "input_sha256": digest(out), "original_manifest_sha256": digest(manifest), "questions": edits})


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for arg in ("root", "source", "raw", "output"):
        cli.add_argument(arg, type=Path)
    cli.add_argument("dataset", choices=("musique", "hotpot"))
    a = cli.parse_args()
    prefix = {"musique": "transfer", "hotpot": "hotpot"}[a.dataset]
    prepare(a.root, a.source, a.raw, a.dataset, prefix, a.output)
