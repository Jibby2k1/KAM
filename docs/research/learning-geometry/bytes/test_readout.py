"""A finite example and an independent enumeration of token streams."""

import unittest
from itertools import product
from math import exp, fsum, log

from readout import MAX_WEIGHT, fit_weight, readout

VOCAB = (b"a", b"b", b"ab", b"abc", b"bd", b"be", b"x")
A, B, AB, ABC, BD, BE, X = range(len(VOCAB))
COUNTS = (7, 6, 5, 4, 0, 1, 2)


def encode(data):
    """Greedy longest match, used only for the toy vocabulary."""
    while data:
        token = max((t for t in VOCAB if data.startswith(t)), key=len)
        yield VOCAB.index(token)
        data = data[len(token):]


def model(history):
    if history == (X,):
        return (.4, .1, .2, .2, 0, 0, .1)
    if history == (X, A):
        return (0, .5, 0, 0, .3, .1, .1)
    if history == (X, AB):
        return (.25, 0, 0, 0, 0, 0, .75)
    if history in ((X, B), (X, A, B)):
        return (0, 1, 0, 0, 0, 0, 0)
    raise AssertionError(f"unexpected history {history}")


def example(prefix=b"ab", **changes):
    args = dict(vocab=VOCAB, encode=encode, probabilities=model,
                counts=COUNTS, anchor=(X,), weight=.25)
    return readout(prefix, **{**args, **changes})


def exact(prefix, probabilities=model):
    """Branch on every next token until output exceeds the visible length."""
    mass = [0.0] * 256

    def visit(history, emitted, p):
        if len(emitted) > len(prefix):
            if emitted.startswith(prefix):
                mass[emitted[len(prefix)]] += p
        elif prefix.startswith(emitted):
            for i, q in enumerate(probabilities(history)):
                if q:
                    visit(history + (i,), emitted + VOCAB[i], p * q)

    visit((X,), b"", 1.0)
    total = fsum(mass)
    return total, tuple(p / total for p in mass)


class ReadoutTest(unittest.TestCase):
    def test_exact_when_completed_encodings_are_unique(self):
        def positive(history):
            values = [i + sum(history) + 1 for i in range(len(VOCAB))]
            return tuple(v / sum(values) for v in values)

        for size in range(4):
            for letters in product(b"abx", repeat=size):
                prefix = bytes(letters)
                if b"ab" in prefix:
                    continue
                with self.subTest(prefix=prefix):
                    r = example(prefix, probabilities=positive)
                    total, expected = exact(prefix, positive)
                    self.assertAlmostEqual(exp(r.log_mass), total)
                    self.assertLess(max(abs(a - b) for a, b in zip(r.M, expected)), 1e-12)
                    self.assertEqual(r.M, r.K)

    def test_missing_completed_history(self):
        total, full = exact(b"ab")
        r = example()
        self.assertAlmostEqual(total, .76)
        self.assertAlmostEqual(exp(r.log_mass), .56)
        # The omitted a,b path has mass .4 * .5 and votes only for b.
        self.assertAlmostEqual(full[ord("b")], .20 / .76)
        self.assertEqual(r.M[ord("b")], 0)
        for byte in range(256):
            omitted = .20 if byte == ord("b") else 0.0
            self.assertAlmostEqual(total * full[byte], .56 * r.M[byte] + omitted)

    def test_cut_weights_and_controls(self):
        r = example()
        self.assertAlmostEqual(r.partial_mass, .36 / .56)
        for row in (r.N, r.U, r.M, r.C, r.F, r.K):
            self.assertEqual(len(row), 256)
            self.assertGreaterEqual(min(row), 0)
            self.assertAlmostEqual(fsum(row), 1.0)
        # Entries are multiples of .01 before normalization.
        expected = [
            (r.N, dict(a=5, x=15)),
            (r.U, dict(c=20, d=12, e=4)),
            (r.M, dict(a=5, x=15, c=20, d=12, e=4)),
            (r.C, dict(a=5, x=15, c=20, d=4, e=12)),
            (r.K, dict(a=5, x=15, c=20)),
        ]
        for row, votes in expected:
            for letter, value in votes.items():
                self.assertAlmostEqual(row[ord(letter)], value / sum(votes.values()))
        for n, u, m, f in zip(r.N, r.U, r.M, r.F):
            self.assertAlmostEqual(m, (1 - r.partial_mass) * n + r.partial_mass * u)
            self.assertAlmostEqual(f, .75 * n + .25 * u)

    def test_no_unfinished_tokens(self):
        self.assertAlmostEqual(example(b"").N[ord("a")], .8)
        # At b both eligible tokens have zero probability. C cannot revive the cut.
        for r in (example(b""), example(b"b")):
            self.assertEqual(r.partial_mass, 0)
            for row in (r.M, r.U, r.C, r.K, r.F):
                self.assertEqual(row, r.N)

    def test_matching_byte_boundary_with_different_history(self):
        # The cut after ab is a boundary of a,b,a. Its own encoding is ab.
        def split_last(data):
            return (A, B, A) if data == b"aba" else encode(data)

        r = example(b"aba", encode=split_last,
                    probabilities=lambda h: (1 / len(VOCAB),) * len(VOCAB))
        self.assertGreater(r.partial_mass, 0)
        self.assertNotEqual(r.M, r.K)
        self.assertEqual(r.K, r.N)

    def test_log_domain_path_scoring(self):
        p = 1e-8
        r = readout(b"a" * 120, (b"a", b"aa"), lambda x: (0,) * len(x),
                    lambda h: (p, 1-p), (0, 0), anchor=(), weight=0)
        self.assertAlmostEqual(r.log_mass, 119 * log(p))
        self.assertAlmostEqual(r.partial_mass, 1 - p)

    def test_calibration(self):
        self.assertAlmostEqual(fit_weight([(.75, .25), (.5, 1)]), .25)
        self.assertEqual(fit_weight([]), 0)
        self.assertEqual(fit_weight([(.2, .2)]), 0)
        self.assertEqual(fit_weight([(.2, 0)]), 0)
        self.assertEqual(fit_weight([(0, .2)]), MAX_WEIGHT)
        with self.assertRaises(ValueError):
            fit_weight([(0, 0)])

    def test_invalid_inputs(self):
        for change in [dict(weight=1), dict(counts=[0]), dict(anchor=(-1,)),
                       dict(vocab=(b"",) + VOCAB[1:]), dict(encode=lambda x: [A]),
                       dict(probabilities=lambda h: (.1,) * len(VOCAB)),
                       dict(probabilities=lambda h: (float("nan"),) * len(VOCAB)),
                       dict(probabilities=lambda h: (1, 0, 0, 0, 0, 0, 0))]:
            with self.subTest(change=change), self.assertRaises(ValueError):
                example(**change)


if __name__ == "__main__":
    unittest.main()
