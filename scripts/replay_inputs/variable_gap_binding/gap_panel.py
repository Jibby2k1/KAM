"""Matched four-record variable-gap lookup panels and physical invariants."""
from dataclasses import dataclass
from hashlib import sha256

import numpy as np

from panel import A, ANSWER, QUESTION, ROLES, VOCAB, digest, make
from regime import alter, plan

WIDTH = 96
SHIFTS = ("short", "record_long", "query_long", "both_long")


@dataclass
class GapPanel:
    view: tuple
    record_lags: np.ndarray
    query_lags: np.ndarray
    record_old: np.ndarray
    query_old: np.ndarray

    def digest(self):
        keys = (self.record_lags, self.query_lags, self.record_old, self.query_old)
        return sha256(digest(self.view).encode() + b"".join(x.tobytes() for x in keys)).hexdigest()


def swap_at(words, left, right):
    left = np.broadcast_to(left, (*words.shape[:-1], left.shape[-1]))
    right = np.broadcast_to(right, left.shape)
    first = np.take_along_axis(words, left, -1).copy()
    second = np.take_along_axis(words, right, -1).copy()
    assert (second >= 56).all()
    np.put_along_axis(words, left, second, -1)
    np.put_along_axis(words, right, first, -1)


def assemble(n, seed, role, *, all_queries=True, iid=False, shifts=SHIFTS):
    field_seed, place_seed = np.random.SeedSequence(seed).spawn(2)
    ordered = make(np.random.default_rng(field_seed), n, 64, role, all_queries)
    if iid:
        ordered = alter(ordered, "iid_full", plan(n, seed))
    old, y, g0, s0, pos0 = ordered
    q = y.shape[1]
    random = np.random.default_rng(place_seed)
    at = np.arange(n)[:, None]
    pos = (11 + 13 * np.arange(4)[None, :] + random.integers(0, 2, (n, 4)))
    qs = np.arange(q)[None, :]
    table_near = random.integers(1, 4, (n, 4))
    table_short = table_near + random.integers(1, 4, (n, 4))
    table_long = random.integers(7, 11, (n, 4))
    query_near = random.integers(1, 4, (n,))
    query_short = query_near + random.integers(1, 4, (n,))
    query_long = random.integers(7, 11, (n,))
    record_order = random.integers(0, 2, (n, 4)).astype(bool)
    query_order = random.integers(0, 2, (n,)).astype(bool)
    original_slots = pos0[:, 0]
    field1 = old[at, 0, 0, original_slots - 2]
    field2 = old[at, 0, 0, original_slots - 1]
    values = old[at, 0, 0, original_slots]
    older = np.where(record_order, field1, field2)
    newer = np.where(record_order, field2, field1)
    raw = random.integers(56, VOCAB, (n, WIDTH), dtype=np.uint8)
    raw[at, pos - table_near] = newer
    raw[at, pos - table_short] = older
    raw[at, pos] = values
    words = np.repeat(raw[:, None, :], q, axis=1)
    first, second = old[:, :, 0, -3], old[:, :, 0, -2]
    words[:, :, -1] = ANSWER
    words[:, :, -12] = QUESTION
    words[at, qs, -1 - query_short[:, None]] = np.where(query_order[:, None], first, second)
    words[at, qs, -1 - query_near[:, None]] = np.where(query_order[:, None], second, first)
    slots = np.broadcast_to(pos[:, None, :], (n, q, 4)).copy()
    gold = pos[at, (pos0 == g0[..., None]).argmax(-1)]
    sham = pos[at, (pos0 == s0[..., None]).argmax(-1)]
    paired = np.stack((words, words.copy()), axis=2)
    pair_rows = np.arange(n)[:, None, None]
    pair_queries = np.arange(q)[None, :, None]
    paired[:, :, 1, :][pair_rows, pair_queries, slots] = 2 * A + 1 - paired[:, :, 1, :][pair_rows, pair_queries, slots]
    result = {}
    for shift in shifts:
        loc = paired.copy() if shift != "short" else paired
        rlong = shift in ("record_long", "both_long")
        qlong = shift in ("query_long", "both_long")
        if rlong:
            swap_at(loc, (pos - table_short)[:, None, None, :], (pos - table_long)[:, None, None, :])
        if qlong:
            swap_at(loc, (-1 - query_short + WIDTH)[:, None, None, None],
                    (-1 - query_long + WIDTH)[:, None, None, None])
        rlag = table_long if rlong else table_short
        qlag = query_long if qlong else query_short
        row = GapPanel((loc, y, gold, sham, slots), rlag, qlag, pos - rlag, WIDTH - 1 - qlag)
        verify(row, role, first, second, rlong, qlong)
        result[shift] = row
    return result


def verify(panel, role, first, second, rlong, qlong):
    x, y, gold, sham, slots = panel.view
    records = x[:, :, :, :52]
    n, q = y.shape[:2]
    assert np.array_equal(x[:, :, 0, -32:], x[:, :, 1, -32:])
    assert (records < 24).sum(-1).min() == 4 and (records < 24).sum(-1).max() == 4
    assert ((records >= 24) & (records < 48)).sum(-1).min() == 4
    at = np.arange(n)[:, None, None, None]
    qs = np.arange(q)[None, :, None, None]
    j = np.arange(2)[None, None, :, None]
    x1 = (records == first[:, :, None, None])
    x2 = (records == second[:, :, None, None])
    for k in range(4):
        values = slots[:, :, k]
        # Every record has one token of each field type in its disjoint window.
        hit1 = np.zeros(y.shape, bool)
        hit2 = np.zeros(y.shape, bool)
        for lag in range(1, 11):
            hit1 |= x1[at, qs, j, (values - lag)[:, :, None, None]][..., 0]
            hit2 |= x2[at, qs, j, (values - lag)[:, :, None, None]][..., 0]
        assert np.array_equal(hit1 & hit2, np.broadcast_to((gold == values)[..., None], y.shape))
    recent = x[:, :, :, -11:-1]
    assert np.array_equal((recent == first[:, :, None, None]).sum(-1), np.ones(y.shape))
    assert np.array_equal((recent == second[:, :, None, None]).sum(-1), np.ones(y.shape))
    assert np.isin((first + second - 24) % 4, ROLES[role]).all()
    actual = x[at, qs, j, gold[..., None, None]][..., 0]
    assert np.array_equal(actual - A, y)
    assert ((slots[:, :, 1:] - slots[:, :, :-1]) > 10).all()
    assert (gold != sham).all()
    assert (y[:, :, 0] == 1 - y[:, :, 1]).all()
    assert ((panel.record_lags >= (7 if rlong else 2)) & (panel.record_lags <= (10 if rlong else 6))).all()
    assert ((panel.query_lags >= (7 if qlong else 2)) & (panel.query_lags <= (10 if qlong else 6))).all()


def fixtures():
    cases = assemble(13, 718113, "test")
    intact = cases["short"]
    for p in cases.values():
        assert np.array_equal(np.sort(p.view[0], -1), np.sort(intact.view[0], -1))
        assert all(np.array_equal(a, b) for a, b in zip(p.view[1:], intact.view[1:], strict=True))


if __name__ == "__main__":
    fixtures()
