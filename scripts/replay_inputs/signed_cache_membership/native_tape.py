"""Seal chronological same-article target blocks and exact-suffix record banks."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from qualify_e243 import ArticleParser, file_attest, parquet_rows

SPAN = 2048
TARGETS = 32
MAX_KEY = 8
WIDTH = 24
TRAIN_EXAMPLES = 32768
DOMAIN = b"kam-native-distant-20261205-v1\0"


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def write(path, data):
    path.write_text(json.dumps(data, indent=2, sort_keys=True) + "\n")


def positions(prefix, target, first_age, last_age, slots):
    found = {}
    for depth in range(MAX_KEY, 0, -1):
        query = prefix[target-depth:target]
        start = max(0, target-last_age-depth)
        stop = target-first_age
        while len(found) < slots and stop >= start + depth:
            match = prefix.rfind(query, start, stop)
            if match < 0:
                break
            j = match + depth
            found.setdefault(target-j, depth)
            stop = j-1
        if len(found) == slots:
            break
    return tuple(found.items())


def make_bank(raw):
    banks = np.zeros((TARGETS, 2, WIDTH, 2), np.uint16)
    for i in range(TARGETS):
        t = SPAN + i
        for part, (lo, hi) in enumerate(((8, 128), (129, SPAN))):
            hits = positions(raw, t, lo, hi, WIDTH)
            banks[i, part, :len(hits)] = np.asarray(hits, dtype=np.uint16).reshape(-1, 2)
    return banks


def slow(raw, t, first_age, last_age):
    matches = []
    for age in range(first_age, last_age+1):
        j = t-age
        key = 0
        for k in range(1, min(MAX_KEY, j)+1):
            if raw[j-k:j] == raw[t-k:t]:
                key = k
        if key:
            matches.append((age, key))
    return tuple(sorted(matches, key=lambda item: (-item[1], item[0]))[:WIDTH])


def fixture():
    rng = np.random.default_rng(21778)
    cases = [
        rng.integers(32, 37, size=SPAN+TARGETS, dtype=np.uint8).tobytes(),
        b"a" * (SPAN+TARGETS),
        bytes(range(256)) * 8 + bytes(range(32)),
        (b"tie vote common echo " * 100)[:SPAN+TARGETS],
    ]
    checks = 0
    for raw in cases:
        for t in (SPAN, SPAN+5, SPAN+31):
            changed = raw[:t] + bytes([42]) * (len(raw)-t)
            for lo, hi in ((8, 128), (129, SPAN)):
                got = positions(raw, t, lo, hi, WIDTH)
                assert got == slow(raw, t, lo, hi) == positions(changed, t, lo, hi, WIDTH)
                checks += 1
    print(f"{checks} exact lexical and future-mutation checks passed")


def block_keys(raw):
    return [raw[t-128:t] for t in range(SPAN, SPAN+TARGETS)]


def candidates(documents, step):
    for article in documents:
        for t in range(SPAN, len(article.body)-TARGETS+1, step):
            yield article, t


def save(out, role, records):
    raw = np.frombuffer(b"".join(x for _, x in records), dtype=np.uint8).reshape(-1, SPAN+TARGETS)
    bank = np.stack([make_bank(x) for _, x in records])
    docs = np.asarray([g for g, _ in records], dtype=np.int32)
    path = out / f"{role}.npz"
    np.savez(path, raw=raw, bank=bank, docs=docs)
    return {"examples": len(docs), "articles": len(set(docs.tolist())), "targets": len(docs)*TARGETS,
            "sha256": sha(path)}


def build(source, out):
    lock = json.loads(Path(__file__).with_name("SOURCE_LOCK_E243.json").read_text())
    paths = {role: source / f"wiki-{role}.parquet" for role in ("train","validation","test")}
    seals = {r: file_attest(p, lock["files"][f"prior_{r}"]) for r,p in paths.items()}
    def articles(role):
        return iter(ArticleParser(parquet_rows(paths[role]), lock["max_source_decoded_bytes_per_shard"], role!="train"))
    reservations = set()
    keys = set()
    hist, eval_records = {}, {}
    for role in ("test", "validation"):
        records = []
        all_docs = list(articles(role))
        new_docs = []
        for a in all_docs:
            ident = {a.title_sha, a.body_sha}
            if ident.isdisjoint(reservations):
                new_docs.append(a)
            reservations |= ident
        for a,t in candidates(new_docs, 128):
            raw = a.body[t-SPAN:t+TARGETS]
            suffix = block_keys(raw)
            if keys.isdisjoint(suffix):
                keys.update(suffix)
                records.append((a.ordinal, raw))
        eval_records[role] = records
    docs = list(a for a in articles("train") if {a.title_sha,a.body_sha}.isdisjoint(reservations))
    pool = [(a, t) for a,t in candidates(docs, 512)]
    order = np.random.default_rng(26091205).permutation(len(pool))
    records = []
    rejects = 0
    for i in order:
        a,t = pool[int(i)]
        raw = a.body[t-SPAN:t+TARGETS]
        if not keys.isdisjoint(block_keys(raw)):
            rejects += 1
            continue
        records.append((a.ordinal, raw))
        if len(records)==TRAIN_EXAMPLES:
            break
    assert len(records)==TRAIN_EXAMPLES
    out.mkdir(mode=0o700, parents=True, exist_ok=False)
    for r, selection in eval_records.items():
        hist[r] = save(out, r, selection)
    assert hist["test"]["articles"]>=24 and hist["test"]["targets"]>=8192
    hist["train"] = save(out, "train", records)
    write(out/"receipt.json", dict(archives=seals, roles=hist, reserved_suffixes=len(keys),
          rejected_sampled_train_blocks=rejects, train_pool=len(pool), train_articles_before_windowing=len(docs)))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("source", nargs="?", type=Path)
    p.add_argument("out", nargs="?", type=Path)
    args=p.parse_args()
    if args.source:
        build(args.source,args.out)
    else:
        fixture()
