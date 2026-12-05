"""Calibrate a prefix-only cache on ordinary bytes and score held article components."""
from argparse import ArgumentParser
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path

import numpy as np

from audit import seal
from cache_ref import TAIL, continuation, wire
from count_model import count_model, data, likelihood
from qualify import WIDTH, blob_hash, select_components, source_reservations
from qualify_e243 import ArticleParser, group_articles, parquet_rows, sha, window_ranges

GRID = np.array([0., .03125, .0625, .125, .25, .5, .75])
COMPONENTS, PER_COMPONENT = 128, 16
PUBLISHER_LIMIT = 3072
ALPHA = set(b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz")


def select_publisher(tape, desc, role):
    rows = data(tape, role, desc)
    file = tape / f"{role}-groups.npy"
    assert blob_hash(file.read_bytes()) == desc[role]["article_array_sha256"]
    groups = np.load(file, allow_pickle=False)
    order = sorted(range(len(rows)), key=lambda j: sha(b"kam-cache-publisher-v1\0" + rows[j].tobytes()))
    subset = order[:PUBLISHER_LIMIT]
    return rows[subset], groups[subset]


def qualify_fresh(tape, desc, first, candidate, root, previous, out):
    lock = json.loads(Path(__file__).with_name("SOURCE_LOCK_E243.json").read_text())
    limit = lock["max_source_decoded_bytes_per_shard"]
    titles, bodies = set(), set()
    seals = {}
    for role in ("train", "validation", "test"):
        path = first / f"wiki-{role}.parquet"
        seals[role] = seal(path, lock["files"][f"prior_{role}"])
        assert seals[role] == desc["seals"][role]
        for a in ArticleParser(parquet_rows(path), limit, True):
            titles.add(a.title_sha)
            bodies.add(a.body_sha)
    seals["candidate"] = seal(candidate, lock["files"]["candidate"])
    archive = list(ArticleParser(parquet_rows(candidate), limit, False))
    reservations, development, plans = source_reservations(root, {a.ordinal: a for a in archive})
    tape_pin = blob_hash((tape / "tape.safe.json").read_bytes())
    old = wire(previous, "fresh", tape_pin)
    used_cues = set(old["groups"].tolist())
    assert len(used_cues) == 128 and not used_cues & reservations
    occupied = {sha(row.tobytes()) for r in ("train", "validation", "test") for row in data(tape, r, desc)}
    occupied.update(development)
    occupied.update(sha(row.tobytes()) for role in ("clean", "cue", "sham") for row in old[role])
    chosen, groups = [], []
    closed = set()
    scopes = Counter()
    components = group_articles(archive)
    eligible = sorted(select_components(components, titles, bodies, reservations | used_cues),
                      key=lambda item: sha(b"kam-ordinary-cache-v1\0" + item[0]))
    accepted = 0
    for _, representative, other in eligible:
        if any(sha(a.body[i:i + WIDTH]) in development for a in other for i in window_ranges(a.body, WIDTH)):
            scopes["dev_component"] += 1
            continue
        pool = {}
        for i in window_ranges(representative.body, WIDTH):
            content = representative.body[i:i + WIDTH]
            digest = sha(content)
            if digest in occupied or digest in closed:
                scopes["overlap_windows"] += 1
                continue
            pool.setdefault(digest, content)
        if len(pool) < PER_COMPONENT:
            scopes["few_windows"] += 1
            continue
        for digest in sorted(pool, key=lambda d: sha(b"kam-cache-window-v1\0" + d))[:PER_COMPONENT]:
            chosen.append(pool[digest])
            closed.add(digest)
            groups.append(accepted)
        accepted += 1
        if accepted == COMPONENTS:
            break
    assert accepted == COMPONENTS and len(closed) == COMPONENTS * PER_COMPONENT
    rows = np.frombuffer(b"".join(chosen), dtype=np.uint8).reshape(-1, WIDTH)
    groups = np.asarray(groups, dtype=np.int32)
    owner = out / "ordinary-private.npz"
    np.savez_compressed(owner, rows=rows, groups=groups)
    receipt = {"tape_sha256": tape_pin, "source": seals, "named_reservations": plans,
               "previous_roles": {"named_held_articles": len(reservations), "fresh_cue_articles": len(used_cues)},
               "source_components": len(components), "eligible_components": len(eligible), "filters": dict(scopes),
               "held_articles": accepted, "held_windows": len(rows), "wire_sha256": blob_hash(owner.read_bytes())}
    return rows, groups, receipt


def shuffled_target(y):
    if 65 <= y <= 90:
        return 65 + (y - 65 - 1) % 26
    if 97 <= y <= 122:
        return 97 + (y - 97 - 1) % 26
    return y


def features(rows):
    shape = (len(rows), WIDTH - 1)
    cache_prob = np.zeros(shape)
    wrong_prob = np.zeros(shape)
    cells = np.zeros(shape, dtype=np.int8)
    alpha = np.zeros(shape, dtype=bool)
    for k, array in enumerate(rows):
        row = array.tobytes()
        for t, label in enumerate(row[1:], 1):
            alpha[k, t - 1] = label in ALPHA
            if t <= 17:
                continue
            prefix = row[:t]
            counts = continuation(prefix)
            if not counts:
                continue
            tail = TAIL.search(prefix)
            position = min(len(tail[0]) if tail else 0, 5)
            dispersion = min(len(counts), 4) - 1
            support = sum(counts.values())
            cells[k, t - 1] = 1 + position * 4 + dispersion
            cache_prob[k, t - 1] = counts[label] / support
            wrong_prob[k, t - 1] = counts[shuffled_target(label)] / support
    return cache_prob, wrong_prob, cells, alpha


def mixer(base, cache, weights):
    return -np.log((1 - weights) * base + weights * cache)


def calibrate(base, cache, cell):
    active = cell > 0
    scores = np.array([mixer(base, cache, g * active).mean() for g in GRID])
    global_weight = float(GRID[np.argmin(scores)])
    weights = np.full(25, global_weight)
    weights[0] = 0
    history = {}
    for q in range(1, 25):
        mask = cell == q
        n = int(mask.sum())
        if n >= 512:
            options = [mixer(base[mask], cache[mask], g).mean() for g in GRID]
            weights[q] = GRID[np.argmin(options)]
        history[str(q)] = {"targets": n, "weight": float(weights[q])}
    return global_weight, weights, {"nll_by_constant": scores.tolist(), "cells": history}


def losses(fitted, rows):
    return np.exp(-list(likelihood(fitted, rows))[-1])


def grade(fitted, rows, groups, constant, weights):
    base = losses(fitted, rows)
    valid, wrong, cell, alpha = features(rows)
    ids, inverse = np.unique(groups, return_inverse=True)
    b, d, f, s = (-np.log(base), mixer(base, valid, constant * (cell > 0)),
                  mixer(base, valid, weights[cell]), mixer(base, wrong, weights[cell]))
    sample = {"all": np.ones_like(alpha), "cache_active": cell > 0, "alphabetic": alpha, "other": ~alpha,
              "cache_wrong": (cell > 0) & (valid == 0), "cache_can_supply": valid > 0}
    rng = np.random.default_rng(616031)
    sample_groups = rng.integers(0, len(ids), size=(12000, len(ids)))
    out = {}
    gr = np.broadcast_to(inverse[:, None], alpha.shape)
    for label, mask in sample.items():
        count = np.bincount(gr[mask], minlength=len(ids))
        assert count.sum() > 0
        scores = {"counts": b, "constant_cache": d, "calibrated_cache": f, "rotated_cache": s}
        sums = {name: np.bincount(gr[mask], weights=arr[mask], minlength=len(ids)) for name, arr in scores.items()}
        info = {"targets": int(count.sum()), "targets_per_article": count.tolist(),
                "nll": {k: float(x.sum() / count.sum()) for k, x in sums.items()}, "sum_per_article": {k: x.tolist() for k, x in sums.items()}}
        for name, control in (("gain_over_counts", "counts"), ("gain_over_rotated", "rotated_cache")):
            gap = sums[control] - sums["calibrated_cache"]
            valid_draw = count[sample_groups].sum(1)
            keep = valid_draw > 0
            draw = gap[sample_groups].sum(1)[keep] / valid_draw[keep]
            info[name] = {"mean": float(gap.sum() / count.sum()), "article_95_interval": np.quantile(draw, [.025, .975]).tolist()}
        out[label] = info
    return out


def fixture():
    x = b" A tiger galloped around the high ground. A wild ti"
    assert continuation(x)[ord("g")] > 0
    assert shuffled_target(ord("h")) == ord("g")
    a = np.frombuffer(x + b"ger" + b" " * (WIDTH - 3 - len(x)), dtype=np.uint8).reshape(1, WIDTH).copy()
    b = a.copy()
    b[:, len(x) + 1:] = ord("z")
    left, right = features(a), features(b)
    for j in (0, 1, 2):
        np.testing.assert_array_equal(left[j][:, :len(x)], right[j][:, :len(x)])
    assert left[0][0, len(x) - 1] > 0 and left[2][0, len(x) - 1] > 0


def main(tape, first, candidate, root, previous, out):
    fixture()
    desc = json.loads((tape / "tape.safe.json").read_text())
    fresh, new_groups, manifest = qualify_fresh(tape, desc, first, candidate, root, previous, out)
    old, old_groups = select_publisher(tape, desc, "test")
    fit = count_model(data(tape, "train", desc))
    dev, _ = select_publisher(tape, desc, "validation")
    cache, _, cell, _ = features(dev)
    constant, weights, calibrator = calibrate(losses(fit, dev), cache, cell)
    result = {"source": manifest, "fit": {"calibration_targets": dev.size - len(dev), "grid": GRID.tolist(),
                                        "constant": constant, **calibrator}, "roles": {}}
    for name, rows, groups in (("fresh", fresh, new_groups), ("publisher", old, old_groups)):
        result["roles"][name] = grade(fit, rows, groups, constant, weights)
    gain = result["roles"]["fresh"]["all"]
    result["gate"] = (gain["gain_over_counts"]["mean"] >= .005 and gain["gain_over_counts"]["article_95_interval"][0] > 0.
                      and gain["gain_over_rotated"]["mean"] > 0.)
    (out / "ordinary-cache.safe.json").write_text(json.dumps(result, sort_keys=True, allow_nan=False) + "\n")


if __name__ == "__main__":
    p = ArgumentParser(description=__doc__)
    for key in ("tape", "first", "candidate", "root", "previous", "out"):
        p.add_argument(key, type=Path)
    main(**vars(p.parse_args()))
