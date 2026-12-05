"""Exact held comparisons for hierarchical byte counts."""
from argparse import ArgumentParser
from pathlib import Path
import json
import sys

import numpy as np

ORDERS = (0, 1, 2, 3, 4, 5, 7)
STRENGTHS = (.25, 1., 4., 16., 64.)


def surprise(prob):
    assert np.isfinite(prob).all() and (prob > 0).all() and (prob <= 1).all()
    return -np.log(prob).mean(axis=0)


def contexts(rows, order):
    """Encode contexts ending immediately before each usable target."""
    if not order:
        return np.zeros(rows[:, 1:].shape, dtype=np.uint64)
    out = np.zeros((len(rows), rows.shape[1] - order), dtype=np.uint64)
    for at in range(order):
        out <<= 8
        out |= rows[:, at:at+out.shape[1]]
    return out


def encode(rows, order):
    start = max(1, order)
    return (contexts(rows, order) << 8) | rows[:, start:]


def table(rows, order):
    x = encode(rows, order)
    keys, joint = np.unique(x, return_counts=True)
    c, i = np.unique(keys >> 8, return_index=True)
    return (keys, joint), (c, np.add.reduceat(joint, i))


def counts(dictionary, query):
    keys, counts = dictionary
    idx = np.minimum(np.searchsorted(keys, query), len(keys)-1)
    return np.where(keys[idx] == query, counts[idx], 0)


def candidates(rows, tables, strengths):
    """Each retained order falls back to shorter available suffixes."""
    width = rows.shape[1]-1
    p = np.broadcast_to(1/256., (len(rows), width, len(strengths))).copy()
    result = {}
    strength = np.asarray(strengths)[None, None, :]
    for order, (joint, context) in enumerate(tables):
        enc = encode(rows, order)
        j = counts(joint, enc)[:, :, None]
        n = counts(context, enc >> 8)[:, :, None]
        start = max(0, order-1)
        p[:, start:] = (j + strength * p[:, start:]) / (n + strength)
        if order in ORDERS:
            result[order] = surprise(p).mean(axis=0)
    return result


def fixture():
    rows = np.array([[3, 9, 2, 4, 255, 7, 5, 6, 4],
                     [3, 2, 4, 9, 241, 7, 0, 2, 3]], dtype=np.uint8)
    assert int(encode(rows, 7)[0, 0]) == int.from_bytes(rows[0, :8].tobytes(), "big")
    for order in range(8):
        joint, context = table(rows, order)
        assert len(joint[0]) and joint[1].sum() == context[1].sum()
        reconstructed = dict(zip(map(int, joint[0]), map(int, joint[1]), strict=True))
        brute = {}
        for row in rows:
            for pos in range(max(1, order), len(row)):
                word = int.from_bytes(row[pos-order:pos+1].tobytes(), "big")
                brute[word] = brute.get(word, 0) + 1
        assert reconstructed == brute
        assert counts(joint, encode(rows, order)).min() >= 1
    test = np.arange(33, dtype=np.uint8).reshape(1, -1)
    other = test.copy()
    other[:, :9] = 200
    for order in range(8):
        assert np.array_equal(encode(test, order)[:, 9:], encode(other, order)[:, 9:])
    model = [table(rows, order) for order in range(8)]
    assert set(candidates(rows, model, STRENGTHS)) == set(ORDERS)


def main(corpus, history, output):
    sys.path.insert(0, str(history))
    from run import AGES, BATCH, SEEDS, atomic_json, raw_source, windows

    train, valid = (raw_source(corpus, split) for split in ("train", "validation"))
    val, val_id = windows(valid, "validation", 741042, 512)
    prepared = {}
    for seed in SEEDS:
        path = history / "rows" / str(seed)
        receipt = json.loads((path / "fit.safe.json").read_text())
        row, seal = windows(train, "train", seed + 830000, AGES[-1]*BATCH)
        assert (seal, val_id) == (receipt["train_sha256"], receipt["validation_sha256"])
        model = [table(row, order) for order in range(8)]
        valid_losses = candidates(val, model, STRENGTHS)
        best = {o: int(np.argmin(loss)) for o, loss in valid_losses.items()}
        selected = min(ORDERS, key=lambda o: (valid_losses[o][best[o]], o))
        prepared[seed] = (model, valid_losses, best, selected, seal)
    # All choices are made before reading the test file.
    atomic_json(output.with_name("ngram-choices.safe.json"), {
        seed: {"context": row[3], "strength_by_order": {o: STRENGTHS[i] for o, i in row[2].items()}}
        for seed, row in prepared.items()})
    test, test_id = windows(raw_source(corpus, "test"), "test", 741043, 1024)
    out = {}
    for seed, (model, val_scores, best, selected, train_id) in prepared.items():
        path = history / "rows" / str(seed) / "test.safe.json"
        ref = json.loads(path.read_text())
        assert ref["test_sha256"] == test_id
        held = candidates(test, model, STRENGTHS)
        out[seed] = {"train_sha256": train_id, "validation_sha256": val_id, "test_sha256": test_id,
                     "selected": selected, "targets": int(test[:, 1:].size),
                     "dot_nll": ref["arms"]["dot"]["nll"], "gru_nll": ref["arms"]["gru"]["nll"],
                     "orders": {o: {"val_nll": float(val_scores[o][i]), "held_nll": float(held[o][i]),
                                    "strength": STRENGTHS[i], "joint_entries": len(model[o][0][0])}
                                for o, i in best.items()}}
    atomic_json(output, out)


if __name__ == "__main__":
    p = ArgumentParser(description=__doc__)
    p.add_argument("corpus", type=Path)
    p.add_argument("history", type=Path)
    p.add_argument("out", type=Path)
    a = p.parse_args()
    fixture()
    main(a.corpus, a.history, a.out)
