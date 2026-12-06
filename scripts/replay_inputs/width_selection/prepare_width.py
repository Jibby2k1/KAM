"""Freeze disjoint source families and make strictly prefix-causal nested banks."""
import argparse
import hashlib
import json
import re
from pathlib import Path

import numpy as np
from pypdf import PdfReader
from tokenizers import Tokenizer
from tokenizers.models import BPE
from tokenizers.pre_tokenizers import ByteLevel

from materialize import window_digests
from prepare_capacity import exclusions
from prepare_pairs import audit_bank, read_lines

CONTEXT = 128
TARGETS = 2048
DEV = {"rba-2025-05-20", "rba-2025-11-04", "old-twain"}


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def collapse(text):
    return " ".join(text.split())


def fed(path):
    pages = [page.extract_text() for page in PdfReader(path).pages]
    assert len(pages) >= 5
    bodies = []
    for index, page in enumerate(pages, start=1):
        m = re.search(rf"(?m)^Page {index} of {len(pages)}\s*$", page)
        assert m
        tail = page[m.end():]
        assert len(tail.split()) > 5
        bodies.append(tail)
    speaker = re.search(r"CHAIR POWELL\.", bodies[0])
    assert speaker
    bodies[0] = bodies[0][speaker.start():]
    return collapse(" ".join(bodies))


def book(path):
    text = path.read_text(encoding="utf-8-sig")
    m = re.search(r"(?ms)^\*\*\* START OF (?:THE|THIS) PROJECT GUTENBERG EBOOK[^\n]*\n(.*?)^\*\*\* END OF (?:THE|THIS) PROJECT GUTENBERG EBOOK", text)
    assert m, path.name
    return collapse(m.group(1))


def roster(prior, work):
    fmt = prior / "format_pairs"
    old_receipt = json.loads((fmt / "source-receipt.json").read_text())
    prior_meta = json.loads((prior / "source-receipt.json").read_text())
    spec = json.loads((work / "held-roster.json").read_text())
    for date, entry in old_receipt["domains"].items():
        name = f"rba-{date}"
        p = fmt / "raw" / f"{date}.html"
        assert sha(p) == entry["raw_sha256"]
        spec[name] = dict(role="dev" if name in DEV else "train", genre="press", file=p)
    for name in ("adams", "jacobs", "twain"):
        key = f"old-{name}"
        p = prior / "raw" / f"{name}.txt"
        assert sha(p) == prior_meta["domains"][name]["raw"][p.name]
        spec[key] = dict(role="dev" if key in DEV else "train", genre="books", file=p)
    for spec_row in spec.values():
        p = spec_row["file"]
        if isinstance(p, str):
            spec_row["file"] = work / "raw" / p
    return spec


def sample(name, ids, genre):
    start = max(CONTEXT, 1024 if genre == "books" else 0)
    eligible = np.arange(start, len(ids))
    assert len(eligible) >= TARGETS
    seed = int.from_bytes(hashlib.sha256(f"width-20261205/{name}".encode()).digest()[:8], "big")
    return np.sort(np.random.default_rng(seed).choice(eligible, TARGETS, replace=False))


def context_keys(ids, positions):
    return {ids[t-CONTEXT:t].tobytes() for t in positions}


def exact_overlap(sequences, candidates):
    found = set()
    for ids in sequences:
        raw = ids.tobytes()
        width = CONTEXT * ids.dtype.itemsize
        stride = ids.dtype.itemsize
        for offset in range(0, len(raw) - width + 1, stride):
            key = raw[offset:offset + width]
            if key in candidates:
                found.add(key)
    return found


def run(base, prior, work):
    pos = prior.parent
    regime = pos.parent
    context = regime.parent
    tokenizer = base / "subword-occurrence-write/model/tokenizer.json"
    neo = Tokenizer(BPE.from_file(str(pos/"gpt-neo/vocab.json"), str(pos/"gpt-neo/merges.txt")))
    neo.pre_tokenizer = ByteLevel(add_prefix_space=False)
    neo.add_special_tokens(["<|endoftext|>"])
    tok = Tokenizer.from_file(str(tokenizer))
    spec = roster(prior, work)
    arrays = {}
    selected = {}
    for name, row in sorted(spec.items()):
        p = row["file"]
        if row["genre"] == "books":
            text = book(p)
        elif p.suffix == ".pdf":
            text = fed(p)
        else:
            text = collapse(" ".join(line for _, line in read_lines(p)))
        ids = np.asarray(tok.encode(text, add_special_tokens=False).ids, dtype=np.uint16)
        np.testing.assert_array_equal(ids, neo.encode(text, add_special_tokens=False).ids)
        arrays[name] = ids
        selected[name] = sample(name, ids, row["genre"])

    reference = [ids for name, ids in arrays.items() if spec[name]["role"] != "held"]
    keys = set().union(*(context_keys(arrays[name], selected[name]) for name, row in spec.items()
                         if row["role"] == "held"))
    shared = exact_overlap(reference, keys)
    prior_windows, prior_receipts = exclusions(base, context, regime, tok)
    rows = {}
    groups = {}
    for name, ids in arrays.items():
        row = spec[name]
        targets = selected[name]
        excluded = 0
        if row["role"] == "held":
            kept = [t for t in targets if ids[t-CONTEXT:t].tobytes() not in shared]
            excluded = len(targets) - len(kept)
            targets = np.asarray(kept)
            assert len(targets) > TARGETS * .97
        bank, checks = audit_bank(ids.astype(np.int32), targets)
        x = ids[targets[:, None] + np.arange(-CONTEXT, 0)]
        dest = work / f"tape-{name}.npz"
        np.savez_compressed(dest, x=x, y=ids[targets], bank=bank.astype(np.uint16))
        aligned = window_digests({name: ids}) if row["role"] == "held" else set()
        assert not (aligned & prior_windows), name
        rows[name] = {
            "role": row["role"], "genre": row["genre"], "source": sha(row["file"]),
            "tokens": len(ids), "targets": len(targets), "causal_checks": checks,
            "eligible_held_windows_checked": len(aligned), "exact_prefix_exclusions": excluded,
            "sha256": sha(dest),
        }
        key = f"{row['role']}/{row['genre']}"
        groups[key] = groups.get(key, 0) + len(targets)
        print(name, row["role"], len(ids), len(targets), flush=True)
    report = dict(domains=rows, counts=groups, tokenizer=sha(tokenizer), prior_receipts=prior_receipts)
    (work/"sources.json").write_text(json.dumps(report, indent=2, sort_keys=True)+"\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("base", type=Path)
    parser.add_argument("prior", type=Path)
    parser.add_argument("work", type=Path)
    args = parser.parse_args()
    run(args.base, args.prior, args.work)
