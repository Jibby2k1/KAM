"""Qualify public LAMBADA data for matched distant-byte lexical edits."""
from argparse import ArgumentParser
from collections import Counter, defaultdict
from dataclasses import dataclass
from hashlib import sha256
import json
from pathlib import Path
import re
import sys
from unicodedata import normalize

PIN = "4aa8d02cd17c719165fc8a7887fddd641f43fcafa4b1c806ca8abc31fabdb226"
WIDTH = 128
WORD = re.compile(r"(?<!\w)[A-Za-z]+(?!\w)")
TARGET = re.compile(r"[A-Za-z]{3,12}")


@dataclass
class Row:
    clean: bytes
    cue: bytes
    sham: bytes
    target: bytes
    other: bytes
    distance: int


def case(word):
    if word.islower():
        return str.lower
    if word.istitle():
        return str.title
    if word.isupper():
        return str.upper
    return None


def group(text):
    return " ".join(normalize("NFKC", text).casefold().split())


def splits(texts):
    seen = set()
    for text in texts:
        normalized = group(text)
        if normalized in seen:
            continue
        seen.add(normalized)
        if " " in text:
            context, target = text.rsplit(" ", 1)
            if TARGET.fullmatch(target) and case(target):
                yield context + " ", target


def band(n):
    return n // 64 > 0


def edit(content, span, original, alternate):
    start, end = span
    encoded = case(original)(alternate).encode()
    assert content[start:end] == original.encode() and len(encoded) == end - start
    return content[:start] + encoded + content[end:]


def select(pairs):
    bins = defaultdict(list)
    counts = Counter(target.lower() for _, target in pairs)
    for word in sorted(counts):
        bins[len(word), word[0]].append(word)
    for whole, target in pairs:
        raw = whole.encode()
        size = WIDTH + 1 - len(target)
        start = len(raw) - size
        if start < 0:
            continue
        records = [(m.group(), (len(whole[:m.start()].encode())-start,
                                 len(whole[:m.end()].encode())-start)) for m in WORD.finditer(whole)]
        matches = [(word, span) for word, span in records if word.lower() == target.lower()]
        if len(matches) != 1:
            continue
        word, span = matches[0]
        distance = size - span[1]
        if span[0] < 0 or distance < 32 or not case(word):
            continue
        shams = [(abs(size-loc[1]-distance), entry, loc) for entry, loc in records
                 if entry.lower() != target.lower() and len(entry) == len(target)
                 and case(entry) == case(word) and loc[0] >= 0 and size-loc[1] >= 32
                 and band(size-loc[1]) == band(distance) and abs(size-loc[1]-distance) <= 24]
        if not shams:
            continue
        _, sham, sham_span = min(shams, key=lambda x: (x[0],x[2]))
        occupied = {word.lower() for word,_ in records} | {target.lower()}
        candidates = [other for other in bins[len(target),target.lower()[0]] if other not in occupied]
        if not candidates:
            continue
        other = min(candidates, key=lambda w: (abs(counts[w]-counts[target.lower()]),
                                             sha256(raw + b"\0" + w.encode()).digest()))
        clean = raw[start:]
        cue_edit = edit(clean, span, word, other)
        sham_edit = edit(clean, sham_span, sham, other)
        assert cue_edit[-32:] == sham_edit[-32:] == clean[-32:]
        assert len(clean) == len(cue_edit) == len(sham_edit) == size
        assert cue_edit != sham_edit and clean != cue_edit and clean != sham_edit
        yield Row(clean, cue_edit, sham_edit, target.encode(), case(target)(other).encode(), distance)


def fixture():
    whole = "a filler "*8 + "Mara likes Zara. " + "long stories "*3
    portfolio = [(whole, "Mara"), ("temporary", "Mira"), ("temporary", "Mary")]
    rows = list(select(portfolio))
    assert len(rows) == 1 and rows[0].distance >= 32
    assert rows[0].cue[-32:] == rows[0].sham[-32:] == rows[0].clean[-32:]
    assert b"Mara" not in rows[0].cue and b"Mara" in rows[0].sham


def prepare(source, corpus, history, stage):
    sys.path.insert(0, str(history))
    from run import AGES, BATCH, SEEDS, atomic_json, raw_source, windows

    material = source.read_bytes()
    assert len(material) == 1819752 and sha256(material).hexdigest() == PIN
    parsed = [json.loads(line) for line in material.splitlines()]
    assert len(parsed) == 5153 and all(set(p) == {"text"} for p in parsed)
    texts = [p["text"] for p in parsed]
    pairs = list(splits(texts))
    rows = list(select(pairs))
    observed = {}
    train = raw_source(corpus, "train")
    for seed in SEEDS:
        ref = json.loads((history / "rows" / str(seed) / "fit.safe.json").read_text())
        raw, digest = windows(train, "train", seed+830000, AGES[-1]*BATCH)
        assert digest == ref["train_sha256"]
        trained = set(map(bytes, raw))
        observed[str(seed)] = sum(row.clean+row.target in trained for row in rows)
    # Private sealed file, used only by the fixed model-side scorer.
    data = [{"distance": r.distance, **{name:getattr(r,name).hex()
            for name in ("clean","cue","sham","other","target")}} for r in rows]
    atomic_json(stage / "private-wire.json", data)
    wire = sha256((stage/"private-wire.json").read_bytes()).hexdigest()
    atomic_json(stage / "source.safe.json", {
        "publisher_sha256": PIN, "original_rows": len(texts),
        "unique_groups": len(set(map(group, texts))), "ascii_final_candidates": len(pairs),
        "eligible_rows": len(rows), "band_32_63": sum(not band(r.distance) for r in rows),
        "band_64_plus": sum(band(r.distance) for r in rows),
        "possible_exact_train_matches": observed, "wire_sha256": wire,
        "suffix_invariance_bytes": 32,
        "minimum_cohort_passed": len(rows) >= 64 and not any(observed.values())
    })


if __name__ == "__main__":
    p = ArgumentParser(description=__doc__)
    for key in ("source","corpus","history","stage"):
        p.add_argument(key, type=Path)
    a = p.parse_args()
    fixture()
    prepare(a.source,a.corpus,a.history,a.stage)
