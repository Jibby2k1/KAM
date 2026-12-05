"""Seal exact-disjoint article-aligned byte windows inside the owner directory."""
from argparse import ArgumentParser
from hashlib import sha256
import heapq
import json
from pathlib import Path

import numpy as np

from audit import WIDTH, seal
from qualify_e243 import ArticleParser, parquet_rows, window_ranges


DOMAIN = b"kam-next-byte-recurrence-reservoir-v1\0"
FIT_WINDOWS = 131072


def scan(path, role, lock):
    return ArticleParser(parquet_rows(path), lock["max_source_decoded_bytes_per_shard"], role != "train")


def items(article):
    for start in window_ranges(article.body, WIDTH):
        body = article.body[start:start + WIDTH]
        yield sha256(body).digest(), body


def evaluation(stream, blocked_titles, blocked_bodies, blocked_windows):
    rows, groups = [], []
    seen_titles = set()
    seen_bodies = set()
    seen_windows = set()
    for article in stream:
        if (article.title_sha in blocked_titles or article.body_sha in blocked_bodies
                or article.title_sha in seen_titles or article.body_sha in seen_bodies):
            continue
        seen_titles.add(article.title_sha)
        seen_bodies.add(article.body_sha)
        for digest, raw in items(article):
            if digest in blocked_windows or digest in seen_windows:
                continue
            seen_windows.add(digest)
            rows.append(raw)
            groups.append(article.ordinal)
    return rows, groups, (seen_titles, seen_bodies, seen_windows)


def training(stream, excluded, num_windows):
    titles, bodies, windows = excluded
    reservoir = []
    seen = set()
    for article in stream:
        if article.title_sha in titles or article.body_sha in bodies:
            continue
        for digest, raw in items(article):
            if digest in windows or digest in seen:
                continue
            seen.add(digest)
            priority = -int.from_bytes(sha256(DOMAIN + digest).digest())
            row = priority, digest, article.ordinal, raw
            if len(reservoir) < num_windows:
                heapq.heappush(reservoir, row)
            elif row > reservoir[0]:
                heapq.heapreplace(reservoir, row)
    assert len(reservoir) == num_windows
    ordered = sorted(reservoir, reverse=True)
    return [v[3] for v in ordered], [v[2] for v in ordered], len(seen)


def save(out, name, raw, groups):
    assert len(raw) == len(groups) and all(len(row) == WIDTH for row in raw)
    x = np.frombuffer(b"".join(raw), dtype=np.uint8).reshape(-1, WIDTH)
    source = np.array(groups, dtype=np.int32)
    paths = (out / f"{name}-bytes.npy", out / f"{name}-groups.npy")
    for path, data in zip(paths, (x, source), strict=True):
        with path.open("xb") as file:
            np.save(file, data, allow_pickle=False)
    return {"windows": len(x), "targets": 128 * len(x), "article_ids": len(set(groups)),
            "byte_array_sha256": sha256(paths[0].read_bytes()).hexdigest(),
            "article_array_sha256": sha256(paths[1].read_bytes()).hexdigest()}


def main(base, out, source):
    locked = Path(__file__).with_name("SOURCE_LOCK_E243.json")
    lock = json.loads(locked.read_text())
    receipt = json.loads(source.read_text())
    assert receipt.get("capacity_gate") is True
    paths = {r: base / f"wiki-{r}.parquet" for r in ("train", "validation", "test")}
    seals = {r: seal(path, lock["files"][f"prior_{r}"]) for r, path in paths.items()}
    assert seals == receipt["archive_seals"]
    test, test_groups, test_seen = evaluation(scan(paths["test"], "test", lock), set(), set(), set())
    validation, validation_groups, validation_seen = evaluation(scan(paths["validation"], "validation", lock), *test_seen)
    # The source audit pins the raw eval archives. For training exclusions,
    # reserve all eval articles/windows, even those no longer sampled for scoring.
    excluded = tuple(a | b for a, b in zip(test_seen, validation_seen, strict=True))
    for role in ("validation", "test"):
        for art in scan(paths[role], role, lock):
            excluded[0].add(art.title_sha)
            excluded[1].add(art.body_sha)
            excluded[2].update(h for h, _ in items(art))
    train, train_groups, train_candidates = training(scan(paths["train"], "train", lock), excluded, FIT_WINDOWS)
    assert len(test) > 1024 and len(validation) > 1024 and set(test).isdisjoint(validation)
    assert set(train).isdisjoint(set(validation) | set(test))
    out.mkdir(mode=0o700, parents=True, exist_ok=False)
    data = {"seals": seals, "eligible_train_windows_before_reservoir": train_candidates,
            "train": save(out, "train", train, train_groups),
            "validation": save(out, "validation", validation, validation_groups),
            "test": save(out, "test", test, test_groups)}
    (out / "tape.safe.json").write_text(json.dumps(data, sort_keys=True, allow_nan=False) + "\n")


if __name__ == "__main__":
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("base", type=Path)
    cli.add_argument("out", type=Path)
    cli.add_argument("receipt", type=Path)
    a = cli.parse_args()
    main(a.base, a.out, a.receipt)
