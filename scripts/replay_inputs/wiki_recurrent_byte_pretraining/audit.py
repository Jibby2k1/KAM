"""Outcome-free corpus capacity and overlap audit for a native next-byte comparison."""
from argparse import ArgumentParser
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
import re

from qualify_e243 import ArticleParser, parquet_rows, window_ranges

ROLES = ("train", "validation", "test")
TOKEN = re.compile(rb"[A-Za-z]{5,}")
WIDTH = 129


def seal(path, spec):
    digest = sha256()
    with path.open("rb") as file:
        for chunk in iter(lambda: file.read(1 << 20), b""):
            digest.update(chunk)
    assert path.stat().st_size == spec["bytes"] and digest.hexdigest() == spec["sha256"]
    return {"bytes": path.stat().st_size, "sha256": digest.hexdigest()}


def candidates(body):
    latest = {}
    out = Counter()
    for hit in TOKEN.finditer(body):
        word = hit[0].lower()
        before = latest.get(word)
        start = hit.start()
        latest[word] = (start, hit.end())
        if before is None or start < 128:
            continue
        pos, end = before
        distance = start - pos
        if 16 <= distance <= 112 and end <= start - 16:
            bucket = "16-31" if distance < 32 else ("32-63" if distance < 64 else "64-112")
            out[bucket] += 1
    return out


def windows(body):
    for off in window_ranges(body, WIDTH):
        yield sha256(body[off:off + WIDTH]).digest()


def audit(base, lock):
    metadata = {}
    streams = {}
    for role in ROLES:
        path = base / f"wiki-{role}.parquet"
        metadata[role] = seal(path, lock["files"][f"prior_{role}"])
        streams[role] = ArticleParser(parquet_rows(path), lock["max_source_decoded_bytes_per_shard"],
                                      keep_last=role != "train")
    seen = {}
    result = {}
    for role in ROLES[1:]:
        titles, bodies, exact = set(), set(), set()
        counts = Counter()
        sizes = Counter()
        for art in streams[role]:
            titles.add(art.title_sha)
            bodies.add(art.body_sha)
            exact.update(windows(art.body))
            current = candidates(art.body)
            sizes["articles"] += 1
            sizes["articles_with_candidate"] += bool(current)
            sizes["body_bytes"] += len(art.body)
            counts.update(current)
        seen[role] = titles, bodies, exact
        result[role] = {**sizes, "source_parse": streams[role].counts(), "cues_by_distance": dict(counts),
                        "cue_targets": sum(counts.values()), "unique_aligned_windows": len(exact)}
    t1, b1, w1 = seen["validation"]
    t2, b2, w2 = seen["test"]
    intersections = {"title": len(t1 & t2), "body": len(b1 & b2), "aligned_window": len(w1 & w2)}
    titles, bodies, exact = t1 | t2, b1 | b2, w1 | w2
    counts = Counter()
    for article in streams["train"]:
        if article.title_sha in titles or article.body_sha in bodies:
            counts["overlapping_articles_excluded"] += 1
            continue
        counts["articles_admitted"] += 1
        for md in windows(article.body):
            counts["eval_window_exclusions" if md in exact else "training_windows"] += 1
    result["train"] = {**counts, "source_parse": streams["train"].counts()}
    ok = counts["training_windows"] >= 100000 and all(result[r]["cue_targets"] >= 300 and
                                                    result[r]["articles_with_candidate"] >= 30 for r in ROLES[1:])
    return {"archive_seals": metadata, "source_capacity": result, "evaluation_role_overlap": intersections,
            "capacity_gate": bool(ok)}


if __name__ == "__main__":
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("publisher_dir", type=Path)
    cli.add_argument("out", type=Path)
    a = cli.parse_args()
    lock = json.loads(Path(__file__).with_name("SOURCE_LOCK_E243.json").read_text())
    receipt = audit(a.publisher_dir, lock)
    tmp = a.out.with_suffix(".pending")
    tmp.write_text(json.dumps(receipt, sort_keys=True, allow_nan=False) + "\n")
    tmp.replace(a.out)
