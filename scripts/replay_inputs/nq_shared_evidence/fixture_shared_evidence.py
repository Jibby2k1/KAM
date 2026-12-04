#!/usr/bin/env python3
"""Invented-only checks of the cross-fit, signed and refitted geometry."""
from copy import deepcopy
import unittest

import numpy as np

from shared_evidence import (
    AGES, ARMS, BANDS, BOOTSTRAP_SEED, FITS, FOLDS, WORLDS, Dimensions, admit, analyze,
    bf16_words, draw_multiplicities, fixed_folds, pooled_rank_spectrum, rank_basis, state_geometry, training_vectors,
)


TEST_DIMS = Dimensions(articles=12, hidden=16, up_width=10, minimum_band=6)


def invented(dims=TEST_DIMS):
    rng = np.random.Generator(np.random.PCG64(811))
    shape = (len(FITS), len(ARMS), len(AGES))
    matrices = np.broadcast_to(np.eye(dims.hidden, dims.up_width, dtype=np.float32),
                               (*shape, dims.hidden, dims.up_width)).copy()
    vectors = np.zeros((*shape, dims.articles, len(WORLDS), dims.hidden), dtype=np.float32)
    for i, a, t in np.ndindex(shape):
        evidence = np.zeros((dims.articles, dims.hidden), dtype=np.float32)
        editorial = np.zeros_like(evidence)
        evidence[:, 0] = 5 + t
        editorial[:, 1] = 5
        evidence[:, 2:dims.up_width] = rng.integers(-1, 2, (dims.articles, dims.up_width - 2))
        editorial[:, 2:dims.up_width] = rng.integers(-1, 2, (dims.articles, dims.up_width - 2))
        common = np.zeros_like(evidence)
        common[:, 3] = 2 + a
        vectors[i, a, t, :, 0] = common + editorial
        vectors[i, a, t, :, 1] = common - evidence
        vectors[i, a, t, :, 2] = common
    return {
        "up_writes": vectors, "up_effective": matrices.copy(), "up_checkpoint": matrices,
        "ids": np.asarray([f"{i:064x}" for i in range(dims.articles)]),
        "widths": np.asarray([3000] * (dims.articles // 2) + [5000] * (dims.articles // 2)),
        "fits": np.asarray(FITS), "arms": np.asarray(ARMS), "ages": np.asarray(AGES), "worlds": np.asarray(WORLDS),
    }


def direct_draws(folds, bands, count):
    rng = np.random.Generator(np.random.PCG64(BOOTSTRAP_SEED))
    raw = []
    for fold in range(FOLDS):
        for band in range(len(BANDS)):
            stratum = np.nonzero((folds == fold) & (bands == band))[0]
            sampled = rng.integers(0, len(stratum), (count, len(stratum)), dtype=np.int64)
            raw.append(stratum[sampled])
    return np.concatenate(raw, axis=1)


def direct_bootstrap(arrays, membership, samples):
    # Invented up spans coincide. Independently refit from expanded donor rows on every draw.
    residuals = arrays["up_writes"][..., -1, :].astype(float) - arrays["up_writes"][..., 1, :]
    control = arrays["up_writes"][..., 0, :].astype(float) - arrays["up_writes"][..., -1, :]
    residuals /= np.linalg.norm(residuals, axis=-1, keepdims=True)
    control /= np.linalg.norm(control, axis=-1, keepdims=True)
    totals = []
    for sample in samples:
        cells = []
        for recipient in range(len(FITS)):
            others = [fit for fit in range(len(FITS)) if fit != recipient]
            for arm in range(len(ARMS)):
                held = []
                for fold in range(FOLDS):
                    train_ids = sample[membership[sample] != fold]
                    test_ids = sample[membership[sample] == fold]
                    paired_mean = residuals[others, arm, -1][:, train_ids].mean(axis=(0, 1))
                    v = paired_mean / np.linalg.norm(paired_mean)
                    x = residuals[recipient, arm, -1][test_ids] @ v
                    z = control[recipient, arm, -1][test_ids] @ v
                    held.extend(x - np.abs(z))
                cells.append(np.mean(held))
        totals.append(np.mean(cells))
    return np.quantile(totals, [.025, .975], method="linear")


class SharedGeometryFixture(unittest.TestCase):
    def test_repeat_and_true_stratified_refit(self):
        arrays = invented()
        ids, bands, *_ = admit(arrays, TEST_DIMS)
        membership = fixed_folds(ids, bands)
        trials = direct_draws(membership, bands, 64)
        weights = draw_multiplicities(bands, membership, len(trials))
        np.testing.assert_array_equal(weights, np.asarray([np.bincount(r, minlength=len(ids)) for r in trials]))
        result = analyze(arrays, TEST_DIMS, draws=64, controls=8)
        self.assertEqual(result, analyze(arrays, TEST_DIMS, draws=64, controls=8))
        self.assertTrue(result["development_direction_gate"])
        np.testing.assert_allclose(result["held_fit"]["endpoint_ci95"],
                                   direct_bootstrap(arrays, membership, trials), atol=5e-15, rtol=0)
        pooled = result["held_fit"]
        self.assertAlmostEqual(pooled["endpoint_mean"], pooled["endpoint_mean_evidence_cosine"]
                               - pooled["endpoint_mean_absolute_editorial_cosine"])
        self.assertTrue(all(result["decision_components"].values()))
        self.assertFalse(result["answer_outcomes_used"])
        self.assertNotIn(ids[1], str(result))
        first_key = f"{FITS[0]}/{ARMS[0]}/{AGES[-1]}"
        self.assertTrue(pooled["ranks"][first_key]["4"]["valid_haar_draws"] > 0)

    def test_held_family_and_held_fit_are_absent(self):
        arrays = invented()
        ids, bands, writes, eff, full = admit(arrays, TEST_DIMS)
        membership = fixed_folds(ids, bands)
        held_fold = int(membership[0])
        train = np.flatnonzero(membership != held_fold)
        state0 = state_geometry(writes[0, 0, 0], eff[0, 0, 0], full[0, 0, 0])
        donors = [state_geometry(writes[j, 0, 0], eff[j, 0, 0], full[j, 0, 0]) for j in (1, 2)]
        _, expected = training_vectors(state0, donors, train)
        changed = writes.copy()
        changed[:, 0, 0, membership == held_fold] = 0
        changed[0, 0, 0, membership != held_fold, 1] *= -2
        state0_changed = state_geometry(changed[0, 0, 0], eff[0, 0, 0], full[0, 0, 0])
        donors_changed = [state_geometry(changed[j, 0, 0], eff[j, 0, 0], full[j, 0, 0]) for j in (1, 2)]
        _, actual = training_vectors(state0_changed, donors_changed, train)
        np.testing.assert_array_equal(actual, expected)

    def test_zero_fit_off_span_and_rank_loss(self):
        arrays = invented()
        arrays["up_effective"][0, 0, -1] = 0
        arrays["up_checkpoint"][0, 0, -1] = 0
        arrays["up_writes"][1, 0, -1, 0, 1, -1] = 4
        result = analyze(arrays, TEST_DIMS, draws=32, controls=4)
        cell = f"{FITS[0]}/{ARMS[0]}/{AGES[-1]}"
        self.assertEqual(result["diagnostics"][cell]["effective_up_rank"], 0)
        self.assertEqual(result["held_fit"]["cells"][cell]["evidence_axis_score"], 0)
        self.assertEqual(result["held_fit"]["cells"][cell]["undefined_recipient_evidence_axes"], 4)
        self.assertEqual(result["held_fit"]["ranks"][cell]["4"]["test_articles"], 0)
        cell = f"{FITS[1]}/{ARMS[0]}/{AGES[-1]}"
        self.assertGreater(result["diagnostics"][cell]["evidence"]["effective_off_span_norm_fraction"]["maximum"], 0)
        eye = np.eye(TEST_DIMS.hidden, TEST_DIMS.up_width, dtype=np.float32)
        writes = np.zeros((TEST_DIMS.articles, len(WORLDS), TEST_DIMS.hidden), dtype=np.float32)
        writes[:8, -1, :8] = np.eye(8, dtype=np.float32)
        writes[:8, 0, 9] = 1
        state = state_geometry(writes, eye, eye)
        spectra = pooled_rank_spectrum([state], np.arange(8))
        self.assertIsNone(rank_basis(state, spectra, 4))
        self.assertIsNotNone(rank_basis(state, spectra, 8))

    def test_drift_fail_closed(self):
        rows = invented()
        self.assertEqual(bf16_words(np.array([1.00390625, 1.01171875], np.float32)).tolist(),
                         [0x3F800000, 0x3F820000])
        cases = (
            ("worlds", np.array(tuple(reversed(WORLDS))), "state order"),
            ("ids", rows["ids"][::-1], "opaque article"),
            ("answer_f1", np.asarray(1.), "capsule fields"),
        )
        for name, value, reason in cases:
            with self.assertRaisesRegex(ValueError, reason):
                admit(rows | {name: value}, TEST_DIMS)
        broken = deepcopy(rows)
        broken["up_effective"][0, 0, 0, 0, 0] = 0.5
        with self.assertRaisesRegex(ValueError, "effective up"):
            admit(broken, TEST_DIMS)
        broken = deepcopy(rows)
        broken["up_writes"][0, 0, 0, 0, 0, 0] = 0.3
        with self.assertRaisesRegex(ValueError, "represented BF16"):
            admit(broken, TEST_DIMS)


if __name__ == "__main__":
    unittest.main()
