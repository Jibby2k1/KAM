"""Offline checks for units, signs, aggregation order, and cluster weighting."""
from math import log2, log
import unittest
import numpy as np

from reduce_channels import analyze, bootstrap_weights, channel, channel_grid, summary


class ChannelTests(unittest.TestCase):
    def test_symmetric_and_unresponsive(self):
        x = np.array([[log(3.), log(3.), 0., 1000.]])
        y = np.array([[-log(3.), log(3.), 0., -1000.]])
        d = channel(x, y)
        h = -.75*log2(.75)-.25*log2(.25)
        np.testing.assert_allclose(d["I"], [[1.-h, 0., 0., 1.]], atol=1.e-12)
        np.testing.assert_allclose(d["G"], [[log2(1.5), .5*log2(.75), 0., 1.]], atol=1.e-12)
        np.testing.assert_allclose(d["information_gap"], 0., atol=1.e-12)
        np.testing.assert_allclose(d["bias_penalty"], [[0., -.5*log2(.75), 0., 0.]], atol=1.e-12)
        self.assertLess(d["reversed_G"][0, 3], -1000.)

    def test_asymmetric_and_reversed(self):
        x, y = log(9.), log(2.)
        d, rev = channel(x, y), channel(y, x)
        self.assertAlmostEqual(float(d["r"]), (.9+1/3)/2)
        self.assertAlmostEqual(float(d["G"]), .5*log2(4*.9/3))
        self.assertAlmostEqual(float(d["bias_penalty"]), -.5*log2(1-((.9-1/3)/(.9+1/3))**2))
        self.assertGreater(d["information_gap"], 0.)
        self.assertAlmostEqual(float(d["I"]), float(rev["I"]))
        self.assertAlmostEqual(float(d["reversed_G"]), float(rev["G"]))

    def test_bls_and_sportsett_orientation(self):
        arms = dict(native=3., swap=-3., sham=3.)
        row = {q: [arms, arms] for q in ("Earlier estimate", "Revised estimate")}
        result = analyze("bls", [{"scores": {m: [row]*2 for m in ("protected", "flash")}}]*3,
                         [[0], [1]])
        b = result["results"]["protected"]["earlier_first"]
        self.assertAlmostEqual(b["swap"]["reversed_G"]["mean"], b["native"]["G"]["mean"])
        self.assertGreater(b["native"]["G"]["mean"], 0.)
        self.assertLess(b["swap"]["G"]["mean"], 0.)
        self.assertEqual(np.sum(b["native"]["phase_counts"]), 6)
        linked = dict(current_nll=1., previous_nll=4.)
        swapped = dict(current_nll=4., previous_nll=1.)
        s_row = [dict(full=linked, swap=swapped, sham=linked)]*2
        s = channel_grid("sportsett", [[s_row]]*3, 1)
        self.assertAlmostEqual(s["native_swap"]["G"][0, 0], b["native"]["G"]["mean"])
        self.assertAlmostEqual(s["native_sham"]["I"][0, 0], 0.)
        self.assertLess(s["native_sham"]["G"][0, 0], 0.)

    def test_component_weights_and_nonlinear_aggregation(self):
        w = bootstrap_weights([[0, 2], [1]], 3, 42)
        np.testing.assert_array_equal(w[:, 0], w[:, 2])
        np.testing.assert_allclose(w.sum(axis=1), 1.)
        x = np.array([[2., -2., 2.]]*3)
        scores = channel(x, -x)
        d = summary(scores, w)
        self.assertAlmostEqual(d["G"]["mean"], scores["G"].mean())
        self.assertLess(d["G"]["mean"], channel(x.mean(), -x.mean())["G"])
        self.assertAlmostEqual(d["G"]["interval"][0], scores["G"][0, 1])
        self.assertAlmostEqual(d["G"]["interval"][1], scores["G"][0, 0])
        with self.assertRaises(AssertionError):
            bootstrap_weights([[0, 2], [1, 2]], 3, 42)


if __name__ == "__main__":
    unittest.main()
