"""Materialize matched prefix-cache fit features and a fresh blind article role."""
from argparse import ArgumentParser
from collections import Counter
import json
from pathlib import Path

import numpy as np

from audit import seal
from cache_ref import wire
from count_model import data
from ordinary import features, fixture
from qualify import WIDTH, blob_hash, select_components, source_reservations
from qualify_e243 import ArticleParser, group_articles, parquet_rows, sha, window_ranges

PARTS = 4
ARTICLES = 128
PER_ARTICLE = 16
SALT = b"kam-joint-memory-text-v1\0"


def write_part(out, name, x, **columns):
    p, q, cell, alpha = features(x)
    assert p.shape == q.shape == cell.shape == alpha.shape == (len(x), WIDTH - 1)
    assert np.all((cell != 0) | ((p == 0) & (q == 0)))
    output = out / f"{name}-private.npz"
    np.savez_compressed(output, p=p.astype(np.float32), wrong=q.astype(np.float32), cells=cell, alpha=alpha, **columns)
    return {"shape": p.shape, "active": int(np.count_nonzero(cell)), "supported": int(np.count_nonzero(p)),
            "wire_sha256": blob_hash(output.read_bytes()), "bytes_sha256": blob_hash(x.tobytes())}


def train(tape, out, part):
    fixture()
    desc = (tape / "tape.safe.json").read_bytes()
    rows = data(tape, "train", json.loads(desc))
    assert 0 <= part < PARTS and len(rows) == 131072
    start, final = part * (len(rows) // PARTS), (part + 1) * (len(rows) // PARTS)
    result = write_part(out, f"part-{part}", rows[start:final])
    result.update({"tape_sha256": blob_hash(desc), "range": [start, final], "part": part})
    (out / f"part-{part}.safe.json").write_text(json.dumps(result, allow_nan=False, sort_keys=True) + "\n")


def qualify(tape, first, candidate, root, lexical, ordinary, out):
    fixture()
    desc_raw = (tape / "tape.safe.json").read_bytes()
    desc = json.loads(desc_raw)
    tape_pin = blob_hash(desc_raw)
    settings = json.loads(Path(__file__).with_name("SOURCE_LOCK_E243.json").read_text())
    caps = settings["max_source_decoded_bytes_per_shard"]
    receipts, titles, bodies = {}, set(), set()
    for role in ("train", "validation", "test"):
        p = first / f"wiki-{role}.parquet"
        receipts[role] = seal(p, settings["files"][f"prior_{role}"])
        assert receipts[role] == desc["seals"][role]
        for a in ArticleParser(parquet_rows(p), caps, True):
            titles.add(a.title_sha)
            bodies.add(a.body_sha)
    receipts["candidate"] = seal(candidate, settings["files"]["candidate"])
    lex = wire(lexical, "fresh", tape_pin)
    lex_prior = set(lex["groups"].tolist())
    assert len(lex_prior) == 128
    ord_manifest = json.loads((ordinary / "ordinary-cache.safe.json").read_text())["source"]
    path = ordinary / "ordinary-private.npz"
    assert blob_hash(path.read_bytes()) == ord_manifest["wire_sha256"] and ord_manifest["tape_sha256"] == tape_pin
    with np.load(path, allow_pickle=False) as raw:
        ordinary_reserve = {sha(x.tobytes()) for x in raw["rows"]}
    assert len(ordinary_reserve) == 2048
    archive = list(ArticleParser(parquet_rows(candidate), caps, False))
    holds, dev, plans = source_reservations(root, {a.ordinal: a for a in archive})
    components = group_articles(archive)
    occupied = {sha(r.tobytes()) for n in ("train", "validation", "test") for r in data(tape, n, desc)}
    occupied.update(sha(r.tobytes()) for x in ("clean", "cue", "sham") for r in lex[x])
    occupied.update(ordinary_reserve | dev)
    picks, groups, ledger, found = [], [], Counter(), set()
    new_digests = set()
    ordinary_components = 0
    ordinary_windows_seen = set()
    eligible = sorted(select_components(components, titles, bodies, holds | lex_prior),
                      key=lambda row: sha(SALT + row[0]))
    for _, rep, members in eligible:
        overlaps = {d for a in members for i in window_ranges(a.body, WIDTH)
                    if (d := sha(a.body[i:i + WIDTH])) in ordinary_reserve}
        if overlaps:
            ordinary_components += 1
            ordinary_windows_seen.update(overlaps)
            continue
        if any(sha(a.body[i:i + WIDTH]) in dev for a in members for i in window_ranges(a.body, WIDTH)):
            ledger["development"] += 1
            continue
        if len(found) == ARTICLES:
            continue
        windows = {}
        for i in window_ranges(rep.body, WIDTH):
            text = rep.body[i:i + WIDTH]
            key = sha(text)
            if key in occupied or key in new_digests:
                ledger["overlap_window"] += 1
                continue
            windows.setdefault(key, text)
        if len(windows) < PER_ARTICLE:
            ledger["insufficient_windows"] += 1
            continue
        for k in sorted(windows, key=lambda h: sha(SALT + h))[:PER_ARTICLE]:
            picks.append(windows[k])
            groups.append(rep.ordinal)
            new_digests.add(k)
        found.add(rep.ordinal)
    assert len(found) == ARTICLES and len(new_digests) == ARTICLES * PER_ARTICLE
    assert ordinary_components >= 128 and ordinary_windows_seen == ordinary_reserve
    x = np.frombuffer(b"".join(picks), np.uint8).reshape(-1, WIDTH)
    y = np.array(groups, dtype=np.int32)
    result = write_part(out, "confirm", x, rows=x, groups=y)
    result.update({"tape_sha256": tape_pin, "article_components": len(found), "excluded_ordinary_components": ordinary_components,
                   "source_component_total": len(components), "source": receipts, "named_roles": plans,
                   "lexical_prior": len(lex_prior), "held_named": len(holds), "filtered": dict(ledger)})
    (out / "confirm.safe.json").write_text(json.dumps(result, sort_keys=True, allow_nan=False) + "\n")


if __name__ == "__main__":
    p = ArgumentParser(description=__doc__)
    p.add_argument("mode", choices=("train", "qualify"))
    p.add_argument("tape", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--part", type=int)
    for key in ("first", "candidate", "root", "lexical", "ordinary"):
        p.add_argument(f"--{key}", type=Path)
    a = p.parse_args()
    if a.mode == "train":
        train(a.tape, a.out, a.part)
    else:
        qualify(a.tape, a.first, a.candidate, a.root, a.lexical, a.ordinary, a.out)
